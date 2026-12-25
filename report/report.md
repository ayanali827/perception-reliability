---
title: "Design of a Perception Model Evaluation and Reliability Framework for Automotive Applications"
author: "Ayan Ali Saleem, Lecturer in Computer Science, SZABIST Hyderabad"
date: "January 2027"
lang: en-GB
---

## 1. Summary

I designed and built a framework that tests how accurate, robust, reliable and fast an object detector is, and how it fails. I demonstrated it on the public KITTI dataset [16] with three systems: PointPillars on LiDAR [15], YOLOv8s on camera images, and a late fusion of both. I evaluated each system on the same 500 validation frames, on clean data and under simulated weather, low light, occlusion, sensor damage and calibration errors. I trained no model.

My three main findings are:

1. **The LiDAR detector depends on point density and range more than on the simulated fog.** With 8 instead of 64 beams, its Car AP falls from {{pp.clean.ap}} to {{pp.beam_reduction_s5.ap}}, a loss of {{pp.beam_reduction_s5.rce}}. In the strongest fog the loss is {{pp.fog_s5.rce}}.
2. **Late fusion did not improve clean accuracy measurably, and it can do harm.** The gain is {{gain.clean}} AP (95 % interval {{ci.clean}}). With a calibration error of 2°, the difference from LiDAR alone is {{gain.miscalibration_2.0deg}} AP.
3. **A single confidence score or monitor is not enough.** Calibration reduces the confidence error of PointPillars from {{pp.clean.dece}} to {{pp.clean.platt}} on clean data, but makes the camera's error larger under strong occlusion ({{yolo.occlusion_patch_s5.dece}} to {{yolo.occlusion_patch_s5.platt}}). No monitor I tested detects that occlusion in more than {{alarm.max.occlusion_patch_s5}} of the frames.

The full pipeline needs {{rt.fus.mean}} ms per frame on average and {{rt.fus.p95}} ms at the 95th percentile on a laptop GPU, within the 100 ms of a 10 Hz LiDAR. My main recommendation is to replace late fusion by a bird's-eye-view (BEV) fusion model that still works when one sensor fails, and to run it together with several complementary monitors.

## 2. Problem and scope

Average accuracy on clean data does not show whether a detector is safe to use. An engineer also needs to know when it fails, whether it signals the failure, and whether it runs in time on the target hardware. The brief asks for a technical framework that answers these questions for object detection, with a small demonstration on public data.

The brief allows 8 to 12 hours, so I set these limits. I use pretrained models and do not train. The headline class is Car. The fusion is deliberately simple. The code is a demonstration, not production software. I separate two roles of the data: results come only from a fixed list of 500 KITTI validation frames, and every tuned value comes from 100 other validation frames, the *tuning slice*.

## 3. Related work

Several benchmarks test 3D detection on corrupted data. Dong et al. [1] define 27 corruptions and publish KITTI-C, whose code I use where it fits. Robo3D [2] studies LiDAR perception, and MultiCorrupt [3] and MSC-Bench [4] study LiDAR-camera fusion. For fusion, BEVFusion [5] keeps the camera stream independent of the LiDAR, UniBEV [6] targets missing sensors, and Dong et al. [8] add a module that stabilises the fused features. Kumar et al. [7] report that BEVFusion loses much less when the camera is occluded than when the LiDAR is. For reliability, Küppers et al. [17] define the calibration error for detectors, Park et al. [9] study the reliability of detection transformers, and Ries et al. [10] apply conformal prediction to detection. For safety, ISO 21448 (SOTIF) [18] addresses hazards that arise without a hardware or software fault. Abrecht et al. [14] list safety concerns specific to deep learning, and [13] studies whether a performance target still applies under each triggering condition. For deployment, [11] quantises PointPillars and [12] proposes a lighter backbone.

## 4. Framework architecture

![Figure 1: (a) The framework I built. (b) The fusion design I propose for production. I did not implement (b).](../figures/architecture.png){width=88%}

Figure 1a shows the framework. Its blocks are:

- **Test conditions.** One function per corruption changes the sensor data before the detector sees it. Every frame has its own random seed, so each condition can be repeated exactly.
- **Detectors.** PointPillars (OpenPCDet, KITTI checkpoint) gives 3D boxes. YOLOv8s (COCO weights, not trained on KITTI) gives 2D boxes. Detections are cached, so metrics can change without running the networks again.
- **Late fusion.** I project each 3D box into the image and match it with the camera boxes.
- **Evaluation harness.** It computes all metrics and writes one JSON file per model and condition, with the code version and a hash of the configuration.
- **Runtime monitors.** They compute signals that need no labels, so a vehicle could compute them while driving.

**How the sensors are combined.** A LiDAR point $\mathbf{x}$ (x forward, y left, z up, in metres) maps to the image by $\mathbf{u} \sim P_2\, R_0\, T_{velo \to cam}\, \mathbf{x}$. I project the eight corners of each 3D box this way and take the enclosing 2D box. The Hungarian algorithm then finds the one-to-one matching with camera boxes of the same class that has the largest total IoU, using only pairs with IoU ≥ 0.5. With LiDAR score $s_L$ and camera score $s_C$, the fused score is

$$s = \begin{cases} 1-(1-s_L)(1-s_C) & \text{matched} \\ \alpha\, s_L & \text{LiDAR only} \end{cases}$$

On the tuning slice, $\alpha$ = {{alpha.value}} gave the best AP, but all candidates from 0.5 to 1.0 lie within {{alpha.spread}} AP. A camera box without a partner is counted but not output, because it has no 3D position. This baseline can therefore change the confidence of a LiDAR box, but it cannot add a car that the LiDAR missed.

Table 1 compares this baseline with BEV fusion (Figure 1b), in which both sensors are encoded into one top-down feature map before detection.

| Aspect | Late fusion (demonstrated) | BEV fusion (proposed) |
|:------------|:------------------------|:------------------------|
| What is combined | Finished boxes and scores | Feature maps, before detection |
| Cars seen by one sensor only | Lost if only the camera sees them, unless depth is estimated | Can be detected from either sensor, if trained for it [5, 6] |
| Failure of one sensor | Easy to isolate and test | Needs training with missing sensors [6] |
| Training | None; models can be replaced separately | Joint training on paired, calibrated data |
| Explaining an error | Simple: every box has a source | Harder: the features are mixed |
| Compute | Two networks and a small matching step | Two encoders, view transform and a shared head |

Table: Table 1: Qualitative comparison of the two fusion designs. I did not measure BEV fusion.

## 5. Evaluation methodology

I measure four axes: accuracy, robustness, reliability and runtime.

**Accuracy.** I use the official KITTI evaluation. Average precision with 40 recall positions is

$$AP_{R40} = \frac{1}{40}\sum_{r \in \{1/40,\dots,1\}} \max_{\tilde r \ge r} p(\tilde r)$$

where $p(r)$ is the precision at recall $r$. A LiDAR or fused Car counts as correct at 3D IoU ≥ 0.7, a camera Car at 2D IoU ≥ 0.5. **The two AP values therefore measure different tasks and must not be compared directly.** Unless stated otherwise, AP is for Car, moderate level. I also report recall by occlusion level and distance. Recall counts every labelled car, including the heavily occluded ones that the moderate level skips.

**Robustness.** The relative corruption error is the share of clean AP lost under corruption $c$ at severity $s$:

$$RCE_{c,s} = \frac{AP_{clean} - AP_{c,s}}{AP_{clean}}$$

**Reliability.** I use four measures. The detection expected calibration error [17] compares confidence with precision in $M = 10$ bins $B_m$ over all $N$ detections:

$$D\text{-}ECE = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\left| prec(B_m) - conf(B_m) \right|$$

The failure AUROC tells how well the confidence separates correct (TP) from false (FP) detections; 0.5 means not at all:

$$AUROC = P(s_{TP} > s_{FP}) + \tfrac{1}{2}P(s_{TP} = s_{FP})$$

The silent-miss rate looks at the safety zone, up to 30 m ahead and 2 m to each side:

$$SMR = \frac{\text{number of cars in the zone without a matching detection with } s \ge 0.3}{\text{number of cars in the zone}}$$

The fourth measure is the number of false positives per frame at the same threshold.

**Runtime.** I measure the latency of each stage (mean, median, 95th percentile) and the peak GPU memory. The budget is 100 ms, the period of a 10 Hz LiDAR.

**Conditions.** Table 2 lists the tests. Every corruption runs at severities 1, 3 and 5 of a 1-to-5 scale; severities of different corruptions are not comparable with each other. `docs/corruptions.md` gives all parameters.

| Challenge | LiDAR | Camera |
|:---------------|:-----------------------------|:-----------------------------|
| Adverse weather | Fog, snow (KITTI-C code) | Fog (own model), snow (KITTI-C code) |
| Low light | Not affected (active sensor) | Darker image with photon and sensor noise (own) |
| Partial occlusion | Local dropout: points removed inside each car box | Grey patch over 10, 30 or 50 % of each object box |
| Sensor damage | 32, 16 or 8 of 64 beams; random point dropout | Gaussian noise, motion blur |
| Sensor failure | 8 of 64 beams | Black image |
| Calibration error | Extrinsics turned by 0.5°, 1° or 2° (fusion only) | – |

Table: Table 2: Test conditions. Fog and snow hit both sensors in the fusion tests; all other conditions hit one sensor while the other stays clean.

**Uncertainty of the results.** I resample the frames 200 times to obtain 95 % intervals for the comparison with the published value and for the effect of fusion. I call an effect significant only if its interval excludes zero. I did not correct for testing several conditions.

## 6. Experiments and results

### 6.1 Clean data

{{table:clean}}

The published value for this PointPillars checkpoint is {{sanity.published}} AP on the full validation set, with the older 11-point metric. I measured {{sanity.r11}} on my 500 frames with the same metric (95 % interval {{sanity.ci}}). The setup therefore reproduces the published result within its uncertainty. For YOLOv8s I have no published KITTI value. I count its trucks and buses as Car, which costs accuracy on KITTI: on the tuning slice, AP is {{tune.car+truck+bus}} with them and {{tune.car}} without.

### 6.2 Corruptions

Figure 2 shows the AP of all three systems, Figure 3 the share of AP lost. Appendix B lists all values.

**LiDAR.** Removing beams is the clearest weakness: 32, 16 and 8 beams cost {{pp.beam_reduction_s1.rce}}, {{pp.beam_reduction_s3.rce}} and {{pp.beam_reduction_s5.rce}} of the AP. Randomly removing 30 % of the points costs only {{pp.point_dropout_s5.rce}}. Whole missing beams leave gaps that random loss does not, which may explain the difference; the beam test also removes far more points. Fog costs at most {{pp.fog_s5.rce}}, but raises false positives from {{pp.clean.fp}} to {{pp.fog_s5.fp}} per frame.

**LiDAR "snow" is in fact a test of reduced sensor range.** AP drops to {{pp.snow_s1.ap}} already at the lowest severity and barely changes after that. To find out why, I ran the same simulator without any snowflakes on the tuning slice. AP still fell from {{tune.clean}} to {{tune.snow_simulator_without_snow_s1}}. The cause is the detection limit inside the simulator, which removes weak, distant returns even in clear air. I keep the result because reduced range is a real failure mode, but it says little about snowfall.

![Figure 2: Car AP against severity. PointPillars (blue) is often hidden behind late fusion (green), because the two are almost equal. Dotted lines: the sensor is not affected by this corruption.](../figures/ap_vs_severity.png){width=76%}

![Figure 3: Share of clean AP lost (RCE, in %) for each model, corruption and severity.](../figures/rce_heatmap.png){width=82%}

**Camera.** Strong noise costs {{yolo.gaussian_noise_s5.rce}}, occlusion {{yolo.occlusion_patch_s5.rce}}, low light {{yolo.low_light_s5.rce}}, snow {{yolo.snow_s5.rce}} and fog {{yolo.fog_s5.rce}}. Motion blur costs {{yolo.motion_blur_s5.rce}}. Mild corruption has little effect; small gains such as {{yolo.motion_blur_s1.ap}} AP with mild blur against {{yolo.clean.ap}} clean are most likely random variation.

### 6.3 Occlusion and distance

![Figure 4: Recall on clean data by occlusion level and distance, at the score threshold 0.3.](../figures/recall_breakdown.png){width=76%}

Natural occlusion hurts the camera more: its recall falls from {{yolo.clean.occ0}} for fully visible to {{yolo.clean.occ2}} for largely occluded cars. For PointPillars it falls from {{pp.clean.occ0}} to {{pp.clean.occ2}}. Distance hurts the LiDAR more: beyond 40 m it finds {{pp.clean.far}} of the cars at 3D IoU 0.7, while the camera keeps {{yolo.clean.far}}. The two match rules differ, but the camera clearly sees many distant cars that the LiDAR detector does not localise well. Late fusion reaches only {{fus.clean.far}} there, because it cannot add them.

### 6.4 Fusion, sensor failure and calibration

{{table:fusion}}

On clean data, the effect of fusion is too small to separate from zero. The only significant gain appears when the LiDAR has 8 beams left. Fusion significantly lowers the AP for snow, low light, motion blur and occlusion at severity 5, and for calibration errors of 1° and more.

**A partly wrong camera does more harm than a blind one.** With a black image there are no matches, all scores stay as they were, and the AP equals LiDAR alone ({{fus.camera_black.ap}}). Strong noise is similar: the camera finds almost nothing, and the AP is unchanged within the uncertainty. With occlusion or a calibration error, some correct boxes gain confidence and others do not. I think this disturbs the ranking of the boxes, on which AP depends. Safe degradation here comes from the design, since the LiDAR path does not need the camera. The reverse does not hold: with 8 LiDAR beams, the fused system keeps only {{fus.beam_reduction_s5.kept}} of its clean AP. It has no answer to a LiDAR failure.

![Figure 5: Effect of a rotation error between LiDAR and camera. The left axis does not start at zero.](../figures/miscalibration.png){width=66%}

The match rate falls from {{fus.clean.match}} to {{fus.miscalibration_2.0deg.match}} at 2° (Figure 5), so it reacts strongly to calibration errors. An error of 0.5° has no significant effect on AP.

### 6.5 Calibration and reliability

{{table:reliability}}

PointPillars and the fusion are overconfident at most scores (Figure 6). The camera is overconfident at low scores and slightly underconfident at high ones. I fitted temperature scaling (one parameter) and Platt scaling (two) on the clean tuning slice. On clean data, Platt scaling gives the lowest error for all three systems. Fusion makes the raw confidence worse, probably because the score rule assumes independent sensors, and because a camera match confirms that a car exists, not that its 3D box is accurate.

![Figure 6: Confidence against precision, without calibration, on clean data and with LiDAR snow at severity 3. Points below the dotted diagonal are overconfident. Bottom: share of detections per confidence bin.](../figures/reliability_diagrams.png){width=66%}

**A calibration made in good conditions does not always survive bad ones.** For the camera under strong occlusion it raises the D-ECE from {{yolo.occlusion_patch_s5.dece}} to {{yolo.occlusion_patch_s5.platt}}. Confidence also loses its power to reveal errors: the camera's AUROC falls from {{yolo.clean.auroc}} to {{yolo.occlusion_patch_s5.auroc}}. Calibration also changes the meaning of a fixed threshold, so the 0.3 threshold must be chosen again after it.

**Silent misses.** PointPillars has no matching box for {{pp.clean.silent}} of the {{pp.clean.zone}} cars in the safety zone. At the looser 3D IoU of 0.5, the number is {{pp.clean.loose}}. On clean data, the detector therefore sees every car in this zone, but places {{pp.clean.silent}} boxes inaccurately. With 8 beams, {{pp.beam_reduction_s5.silent}} cars are missed, and {{pp.beam_reduction_s5.loose}} even at the looser limit. Late fusion leaves the clean numbers unchanged.

### 6.6 Computational constraints

I measured an {{rt.fus.gpu}} (6 GB) with an {{rt.fus.cpu}} processor, in performance mode and on mains power.

{{table:runtime}}

![Figure 7: Mean time per stage, 95th percentile and the 100 ms budget.](../figures/runtime_breakdown.png){width=76%}

No frame of the main run exceeded 100 ms. In a repeated run the 95th percentile of the pipeline was {{rt2.fus.p95}} ms, its slowest frame took {{rt2.fus.max}} ms, and one PointPillars frame took {{rt2.pp.max}} ms. The average has a comfortable margin, but the worst case does not.

- **Processing.** The LiDAR network ({{rt.fus.lidar_inference.mean}} ms) is the largest stage. LiDAR preprocessing on the CPU ({{rt.fus.lidar_preprocess.mean}} ms) is next and varies more (95th percentile {{rt.fus.lidar_preprocess.p95}} ms). Moving it to the GPU and running the two sensors in parallel are the first optimisations I would try.
- **Memory.** The pipeline allocates at most {{rt.fus.memory}} MB of GPU memory; PyTorch reserves {{rt.fus.reserved}} MB. The checkpoints take {{rt.fus.checkpoint}} MB. Both networks fit easily on this GPU, but an automotive computer shares its memory with many other functions.
- **What is missing.** The times exclude sensor and disk delay and the monitors. An embedded automotive computer has other power, thermal and memory limits, so these values do not transfer to it. Reduced precision is the usual next step, but it must be checked for accuracy: Fuengfusin et al. [11] report that direct quantisation of PointPillars often degrades it, and keep the sensitive layers in floating point.

## 7. Failure analysis

Table 3 to Table 6 show how often the systems fail. Table 7 describes five failure scenarios in the terms of SOTIF [18]: a trigger exposes a functional insufficiency, which can lead to a hazard. Strictly, a broken sensor (F4) or a shifted one (F5) is a fault and belongs to functional safety. I list them here because the framework tests them in the same way.

| Scenario and trigger | Functional insufficiency | Possible hazard | How I measured it | Evidence | Mitigation |
|:-----------|:-------------|:------------|:------------|:-----------------|:-------------|
| **F1** Fog, or reduced LiDAR range | Weak returns are lost; low image contrast | Car ahead detected late or not at all | Fog and snow on both sensors | Fog: camera RCE {{yolo.fog_s5.rce}}, LiDAR {{pp.fog_s5.rce}}. Reduced range ("snow"): {{pp.snow_s5.silent}} of {{pp.snow_s5.zone}} cars in the zone missed | Lower speed in fog; contrast and point-count monitors; other sensor types |
| **F2** Low light | Dark, noisy image | Car missed by the camera; weaker confirmation of LiDAR boxes | Darkening with photon noise | Camera RCE {{yolo.low_light_s5.rce}}; fusion {{gain.low_light_s5}} AP against LiDAR alone | Brightness monitor; trust the camera less; train on night data |
| **F3** Partial occlusion | Too little visible surface | Late braking for a partly hidden car | Recall by occlusion level; patches; local dropout | Camera RCE {{yolo.occlusion_patch_s5.rce}}; clean camera recall {{yolo.clean.occ0}} → {{yolo.clean.occ2}} | Tracking over time; occlusion in training; BEV fusion |
| **F4** Sensor failure | Fusion depends on the LiDAR | Loss of 3D detection | Black camera; 8 of 64 beams | Black camera: {{fus.camera_black.kept}} of clean fused AP kept; 8 beams: {{fus.beam_reduction_s5.kept}} | Density monitor; safe stop; BEV fusion trained with missing sensors [5, 6] |
| **F5** Sensor moved, calibration wrong | Boxes are matched wrongly or not at all | Fused output worse than one sensor, without warning | Rotation of 0.5°, 1°, 2° | At 2°: {{gain.miscalibration_2.0deg}} AP against LiDAR alone; match rate {{fus.clean.match}} → {{fus.miscalibration_2.0deg.match}} | Match-rate monitor over many frames; online calibration; fall back to LiDAR |

Table: Table 7: Failure scenarios. Evidence at the highest severity unless stated. The mitigations are proposals that I did not test.

**Runtime monitors.** A frame raises an alarm when its signal leaves the range that covers 95 % of the clean tuning frames.

{{table:monitors}}

Each monitor covers some failures and is blind to others. Contrast detects fog and camera snow, brightness detects low light, and point density detects missing beams. Strong noise, which costs the camera {{yolo.gaussian_noise_s5.rce}} of its AP, hardly moves the two image signals; only the match rate reacts ({{alarm.match_rate.gaussian_noise_s5}}). Occlusion is the dangerous gap: no signal exceeds {{alarm.max.occlusion_patch_s5}}. A 2° calibration error triggers the match-rate alarm in {{alarm.match_rate.miscalibration_2.0deg}} of single frames. Averaging over many frames should detect it more surely, because such an error persists, but I did not test this.

![Figure 8: Mean signal of each condition against its AP. A useful health indicator would rise steadily with AP.](../figures/monitor_correlation.png){width=88%}

No signal alone tracks accuracy well (Figure 8). The highest Spearman correlation with AP is {{rho.points_in_view}}, for the points in view; for the match rate it is {{rho.match_rate}}. The monitors are therefore better used as separate alarms for known causes than as one measure of quality.

![Figure 9: One success and two failures, picked by a fixed rule and not by hand. Left: camera image. Right: LiDAR from above.](../figures/qualitative_scenes.png){width=84%}

In the fog example of Figure 9, {{frame.fog.found}} of {{frame.fog.cars}} cars are matched, against {{frame.fog.found_clean}} on clean data. The picture shows boxes at all three unmatched cars, but they are not accurate enough for 3D IoU 0.7. In the calibration example, the LiDAR boxes are visibly shifted, and the matches fall from {{frame.miscalibration.matches_clean}} to {{frame.miscalibration.matches}}.

## 8. Limitations

- **Simulated conditions.** All corruptions are synthetic. I have no real night, rain, fog or snow data. Real weather also changes the road, the traffic and the sensor surfaces. The occlusion tests use the labels to place the damage, so they are targeted stress tests.
- **Simulator artefacts.** LiDAR snow shows a reduced range, as explained above. I rescaled the intensities for the fog simulator, so my fog results are not comparable with published KITTI-C values; without the rescaling, fog looks worse (severity 5 on the tuning slice: {{tune.fog_unscaled_s5}} instead of {{tune.fog_scaled_s5}} AP). The simulated fog echo has a constant strength. Camera fog has visible edges in the sky, where the LiDAR gives no depth. KITTI does not store the beam number of a point, so I estimated it from the elevation.
- **Small sample.** I used 500 frames of one dataset, one random seed and one detector per sensor. The safety zone holds only {{pp.clean.zone}} cars, so one car changes the silent-miss rate by more than a percentage point. My intervals treat frames as independent. KITTI frames come from a limited number of drives, so the true uncertainty is larger; [13] finds that KITTI has too few independent sequences to confirm performance targets.
- **Camera baseline.** YOLOv8s is not trained on KITTI and is judged by an easier 2D rule.
- **Fusion baseline.** Late fusion is a simple reference. My findings about it do not apply to learned fusion. I applied calibration errors as pure rotations about one axis.
- **Monitors.** The correlations use between 16 and 32 related conditions. I give them without significance tests, and they may not hold for other conditions.
- **Runtime.** The timings come from a laptop, not from automotive hardware.

## 9. Recommendations

1. **Move to BEV fusion that tolerates a missing sensor,** along the lines of BEVFusion [5] and UniBEV [6]. My baseline cannot use cars that only the camera sees and fails with the LiDAR. Run the candidate through the same conditions before accepting it.
2. **Run complementary monitors with alarm limits.** I suggest contrast, brightness, point density and the match rate averaged over time, each linked to a reaction such as a lower speed or LiDAR-only mode. Develop a new signal for occlusion, for example from tracking.
3. **Treat uncertainty per condition.** Use calibrated scores, check them in every condition, and set the threshold after calibration. Conformal prediction [10] can add statistical guarantees, but only for data similar to its calibration data.
4. **Validate on real adverse-weather and night data,** counted in independent drives and not in frames. This is the most important test before any safety claim.
5. **Profile on the target computer.** Run a TensorRT sweep over FP32, FP16 and INT8 with the accuracy and reliability metrics of this report, since a faster model may be less reliable [11]. A lighter backbone [12] is an alternative.
6. **Make the framework a release gate.** Each new model version runs all conditions. A drop in any condition blocks the release, not only a drop in the clean average.

## 10. References

{{references}}

<div class="appendix">

## Appendix A: Reproducibility

Every measured result in this report is filled in by a script from the JSON files in `results/`; `report/tables/numbers_used.md` lists each number with its source file. The environment is Linux, Python 3.10, PyTorch 2.1.2 and CUDA 12.1; `setup/INSTALL.md` gives the installation and `configs/default.yaml` all settings. The main commands are:

| Step | Command |
|:----------------------------|:------------------------------------------|
| Prepare data, choose frames | `python src/prepare_kitti.py`, `python src/make_splits.py` |
| Clean baselines | `python src/run_lidar.py`, `python src/run_camera.py`, `python src/check_baseline.py` |
| Corruption sweep | `python src/run_sweep.py` |
| Fusion and its intervals | `python src/fuse.py`, `python src/fusion_uncertainty.py` |
| Calibration and monitors | `python src/reliability.py`, `python src/monitors.py` |
| Runtime | `python src/profile_runtime.py` |
| Figures and report | `python src/make_figures.py`, `python src/build_report.py` |
| Tests | `python -m pytest tests` |

## Appendix B: Full results

{{table:full_sweep}}

{{table:full_fusion}}

</div>
