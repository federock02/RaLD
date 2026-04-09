#!/bin/bash
set -e

echo "=== RaLD Training Setup ==="

# ============================================================
# 1. System dependencies
# ============================================================
apt-get update -qq
apt-get install -y -qq git build-essential python3-dev python3-venv

# ============================================================
# 2. Python virtual environment
# ============================================================
python3 -m venv /opt/rald_venv
source /opt/rald_venv/bin/activate

# ============================================================
# 3. Upgrade pip
# ============================================================
pip install --upgrade pip

# ============================================================
# 4. requirements.txt packages
# ============================================================
pip install \
    absl-py==2.1.0 \
    accelerate==1.6.0 \
    addict==2.4.0 \
    ConfigArgParse==1.7 \
    contourpy==1.3.1 \
    easydict==1.13 \
    fire==0.7.0 \
    h5py==3.13.0 \
    imageio==2.37.0 \
    joblib==1.4.2 \
    matplotlib==3.10.1 \
    numba==0.61.2 \
    numpy==2.2.6 \
    open3d==0.19.0 \
    packaging==24.1 \
    Pillow==11.0.0 \
    plotly==6.0.0 \
    portalocker==3.1.1 \
    protobuf==6.30.0 \
    pyquaternion==0.9.9 \
    PyYAML==6.0.2 \
    scikit-image==0.25.2 \
    scikit-learn==1.6.1 \
    scipy==1.15.2 \
    SharedArray==3.2.4 \
    six==1.17.0 \
    tensorboard==2.19.0 \
    tensorboardX==2.6.2.2 \
    termcolor==2.5.0 \
    tqdm==4.67.1 \
    trimesh==4.6.2 \
    PyMCubes==0.1.6 \
    pybind11==2.13.6 \
    line_profiler==4.2.0 \
    llvmlite==0.44.0

# ============================================================
# 5. Core ML packages
# ============================================================
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

pip install spconv-cu124==2.3.8
pip install timm==1.0.14
pip install einops==0.8.1

# FIX 1: Point to the wheels and disable build isolation so it finds PyTorch
pip install torch_cluster -f https://data.pyg.org/whl/torch-2.5.1+cu124.html --no-build-isolation

pip install pandas==2.2.3
pip install natsort==8.4.0

# ============================================================
# 6. pcdet package
# ============================================================
cd /tmp
rm -rf pcdet
git clone https://github.com/open-mmlab/pcdet.git
cd pcdet

# FIX 2: Build directly from the master branch (which natively has the v0.6.0 PyTorch 2.x code)
# NO git checkout command here!
python setup.py develop
cd /

# ============================================================
# 7. Verify installation
# ============================================================
python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')
import spconv
print('spconv: OK')
import pcdet
print('pcdet: OK')
"

echo "=== Setup complete ==="
echo "Activate with: source /opt/rald_venv/bin/activate"