#!/usr/bin/env bash
# Runs Phases 3 to 9: clean baselines, corruptions, fusion, reliability, runtime, figures, report.
# Finished steps are skipped because their result files exist.
# Usage: bash run_all.sh            run what is missing
#        bash run_all.sh --force    run everything again and overwrite the results
#        PYTHON=/path/to/python bash run_all.sh    use another interpreter
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
unset PYTHONPATH            # ROS adds packages here that break this environment
PYTHON=${PYTHON:-python}

case "${1:-}" in
    "" | --force) ;;
    -h | --help) sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
esac
FORCE=("$@")

step() {                    # step <title> <script> [options]
    echo "== $1"
    "$PYTHON" "src/$2" "${@:3}" "${FORCE[@]}"
}

# Phase 3: clean baselines on both frame lists
for split in val_subset tune_slice; do
    step "PointPillars, clean, $split" run_lidar.py --split "$split"
    step "YOLOv8s, clean, $split" run_camera.py --split "$split"
done
step "Comparison with the published AP" check_baseline.py
step "Class mapping (tuning slice)" compare_class_maps.py
# Phase 4: corruptions
step "Corruption sweep" run_sweep.py
step "Corruption choices (tuning slice)" compare_corruption_choices.py
# Phase 5: fusion
step "Late fusion" fuse.py
step "Intervals of the fusion gain" fusion_uncertainty.py
# Phase 6: reliability
step "Confidence calibration" reliability.py
step "Runtime monitors" monitors.py
# Phase 7: runtime. Nothing else may use the GPU or CPU during this step.
step "Latency and memory" profile_runtime.py
# Phases 8 and 9
step "Figures" make_figures.py
step "Report" build_report.py
echo "Done: report/report.pdf"
