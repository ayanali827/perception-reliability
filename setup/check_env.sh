#!/usr/bin/env bash
# Quick environment check for the perception reliability project (Linux).
# Usage: bash setup/check_env.sh
set -u

echo "== OS =="; uname -a; (lsb_release -ds 2>/dev/null || cat /etc/os-release | head -2)
echo; echo "== CPU / RAM =="; nproc; free -h | head -2
echo; echo "== Disk free in project folder (need ~80 GB for KITTI + corruptions) =="; df -h .
echo; echo "== NVIDIA GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  nvidia-smi | grep -i "CUDA Version" || true
else
  echo "nvidia-smi NOT found: no NVIDIA driver. OpenPCDet needs CUDA -> use Kaggle/Colab GPU instead."
fi
echo; echo "== CUDA toolkit (nvcc) =="; (nvcc --version 2>/dev/null | tail -2) || echo "nvcc not found (needed to compile OpenPCDet ops)"
echo; echo "== Python / conda =="; (python3 --version); (conda --version 2>/dev/null || echo "conda not found (miniconda recommended)")
echo; echo "== gcc =="; (gcc --version | head -1) || echo "gcc not found"
echo; echo "== pandoc (for report PDF/DOCX) =="; (pandoc --version | head -1) || echo "pandoc not found"
echo; echo "== KITTI zips present in data/kitti/raw =="; ls -lh data/kitti/raw 2>/dev/null || true
