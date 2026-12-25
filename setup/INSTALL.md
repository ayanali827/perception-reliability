# Installation (Linux) — commands that actually worked

Machine used: Ubuntu 22.04.5, kernel 6.8.0-149, 12 CPU cores, 22 GB RAM,
NVIDIA RTX 4050 Laptop GPU (PCI 10de:28a1), driver 580.196.07, gcc 11.4.0, conda 25.9.1.

Status: **complete; all smoke tests pass on the GPU (2026-12-18).**

**ROS users:** run `unset PYTHONPATH` first in every terminal used for this project. ROS Humble
adds its own site-packages there, and its `launch_testing` plugin stops pytest from starting.

## 0. NVIDIA driver with Secure Boot
With Secure Boot on, the DKMS-built `nvidia.ko` is signed with the local MOK key, which
must be enrolled or the kernel refuses it (`modprobe: ERROR: could not insert 'nvidia':
Key was rejected by service`):
```bash
sudo mokutil --import /var/lib/shim-signed/mok/MOK.der   # set a one-time password
# reboot -> MOK Manager -> Enroll MOK -> Continue -> Yes -> password -> Reboot
nvidia-smi                                                # must list the GPU
```
Alternative: disable Secure Boot in the UEFI setup.

## 1. Conda environment
```bash
conda create -y -n percep python=3.10
# pandoc from the default channel, with CPython pinned. Do NOT pull it from conda-forge
# unpinned: the solver replaced CPython with GraalPy 3.10.8 and broke the ssl module.
conda install -y -n percep python=3.10.22 pandoc
conda activate percep
```

## 2. Python packages (no torch yet)
```bash
pip install "numpy<2" scipy pandas matplotlib pyyaml tqdm opencv-python scikit-learn \
    numba pytest tensorboardX easydict scikit-image SharedArray pyquaternion gdown
pip install spconv-cu121==2.3.8          # pulls cumm-cu121 0.7.11 (spconv 2.3.8 needs cumm < 0.8)
```

## 3. Third-party code
```bash
cd third_party
git clone --depth 1 https://github.com/open-mmlab/OpenPCDet.git          # commit 233f849 (2025-10-08)
git clone --depth 1 https://github.com/thu-ml/3D_Corruptions_AD.git      # commit 48c23f7 (2024-10-09)
cd ..
```

## 4. PointPillars checkpoint (OpenPCDet model zoo, KITTI, 18 MB, Google Drive)
```bash
mkdir -p checkpoints
gdown 1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm -O checkpoints/
# -> checkpoints/pointpillar_7728.pth
# sha256 4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2
```

## 5. PyTorch (CUDA 12.1 build) and the CUDA compiler
Why cu121: the RTX 4050 (Ada, sm_89) needs CUDA ≥ 11.8; driver 580 supports CUDA ≤ 13.0
(any 12.x runtime works); spconv 2.3.x and OpenPCDet have known-good builds with
torch 2.1 + CUDA 12.1. nvcc comes from conda so no sudo or system CUDA is needed, and its
version (12.1) matches torch's CUDA build, which `torch.utils.cpp_extension` requires.
```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121   # 2.2 GB
conda install -y -n percep -c nvidia/label/cuda-12.1.1 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev python=3.10.22                                # 1.26 GB
# constraints keep ultralytics from upgrading torch/numpy
printf 'torch==2.1.2+cu121\ntorchvision==0.16.2+cu121\nnumpy==1.26.4\n' > /tmp/constraints.txt
pip install ultralytics -c /tmp/constraints.txt                                               # 8.4.245
```

## 6. Build OpenPCDet
setuptools ≥ 81 (conda shipped 84.2.1) no longer contains `pkg_resources`, which
torch 2.1's `cpp_extension` imports → `ModuleNotFoundError: No module named 'pkg_resources'`.
Downgrade first. `TORCH_CUDA_ARCH_LIST` is set explicitly because the arch cannot be
auto-detected when no GPU is visible at build time.
```bash
pip install "setuptools<70"                                                                    # 69.5.1
cd third_party/OpenPCDet
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8
python setup.py develop          # pcdet 0.6.0+233f849; 7 CUDA extensions, sm_89
cd ../..
```

## 7. av2 and kornia (needed to import `pcdet.datasets`)
OpenPCDet imports every dataset class at startup, including Argoverse 2, which needs `av2`.
`av2` does not pin `kornia`, and pip picks 0.8.2, which torch 2.1.2 cannot compile with
TorchScript. 0.7.0 and 0.7.4 also failed at import in my check; 0.6.12 works.
```bash
pip install -c /tmp/constraints.txt av2==0.3.6 kornia==0.6.12
```

### numba for the official KITTI evaluation
OpenPCDet's `rotate_iou.py` does not compile with numba 0.66-0.68 (`TypeError: Signature mismatch`),
and numba 0.58-0.62 crashes (segmentation fault) with NVIDIA driver 580. 0.63.1, 0.64.0 and 0.65.1 work.
```bash
pip install -c /tmp/constraints.txt numba==0.65.1     # with llvmlite 0.47.0
```

## 8. Verify
```bash
python -c "import torch, spconv, pcdet, ultralytics; print(torch.__version__, torch.cuda.is_available())"
```
Verified versions: torch 2.1.2+cu121, torchvision 0.16.2+cu121, cuDNN 8902, numpy 1.26.4,
spconv-cu121 2.3.8, cumm-cu121 0.7.11, pcdet 0.6.0+233f849, ultralytics 8.4.245,
nvcc 12.1.105, pandoc 3.15. `pip check`: no broken requirements.
av2 0.3.6, kornia 0.6.12. `torch.cuda.is_available()` → True.
All versions: `setup/requirements-lock.txt` (`pip freeze`, for reference).

```bash
unset PYTHONPATH
python -m pytest tests/test_environment.py -q     # 3 passed: CUDA matmul, compiled 3D IoU op, PointPillars forward
python -m pytest tests -q                         # all tests (needs the KITTI links from step 9)
```

## 9. KITTI data (Phase 1)
`<source>` holds the extracted `data_object_{image_2,velodyne,calib,label_2}/training/...` folders.
They are linked, not copied. The `data/kitti` folder shipped with OpenPCDet is kept as `kitti_shipped`.
```bash
unset PYTHONPATH
python src/prepare_kitti.py --source <source>   # links, official split files, kitti_infos_val.pkl
python src/make_splits.py                       # splits/val_subset.txt (500), splits/tune_slice.txt (100)
python src/kitti_utils.py                       # figures/debug_projection.png
```

## 10. YOLOv8s weights (22 MB, COCO-pretrained)
```bash
curl -fL -o checkpoints/yolov8s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt
sha256sum checkpoints/yolov8s.pt   # 1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a
```

## 11. Corruption code (Phase 4)
Only these three packages are added; open3d, h5py and mmdet3d are imported by KITTI-C but not needed here.
```bash
pip install --no-deps --no-build-isolation imagecorruptions==1.1.2 PyMieScatt==1.8.1.1 shapely==2.1.2
mkdir -p data/fog_tables
for a in 0.005 0.01 0.02 0.03 0.06; do
  f=integral_0m_to_200m_stepsize_0.1m_tau_h_20ns_alpha_$a.pickle
  curl -fL -o data/fog_tables/$f https://raw.githubusercontent.com/MartinHahner/LiDAR_fog_sim/main/integral_lookup_tables/original/$f
done
```
The first snow run computes scattering tables (about 20 s) and stores them in `third_party/3D_Corruptions_AD/utils/`.
