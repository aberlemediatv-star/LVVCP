#!/usr/bin/env bash
#
# Setup script for running LVVCP on macOS with Apple Silicon (M1/M2/M3/M4).
# Uses a conda environment with PyTorch MPS backend.
#
set -euo pipefail

ENV_NAME="lvvcp"

echo "=== LVVCP Mac Setup ==="
echo ""

# 1. Create/reuse conda environment
if conda info --envs 2>/dev/null | grep -q "^${ENV_NAME} "; then
    echo "Conda environment '${ENV_NAME}' already exists — activating."
else
    echo "Creating conda environment '${ENV_NAME}' with Python 3.11 …"
    conda create -y -n "${ENV_NAME}" python=3.11
fi

# Activate (works inside a script via conda run)
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

# 2. Install PyTorch with MPS support
echo ""
echo "Installing PyTorch (MPS-enabled) …"
pip install --upgrade torch torchvision

# 3. Install remaining dependencies
echo ""
echo "Installing project dependencies …"
pip install -r requirements_mac.txt

# 4. Download RAFT pre-trained weights
echo ""
echo "Downloading RAFT pre-trained models …"
python -c "from RAFT_custom.download_models import download_raft_models; download_raft_models()"

# 5. Quick sanity check
echo ""
echo "Sanity check — detecting device:"
python -c "
from device_utils import get_best_device
dev = get_best_device()
print(f'  Best available device: {dev}')
import torch
print(f'  PyTorch version: {torch.__version__}')
if dev == 'mps':
    x = torch.randn(2, 3, device='mps')
    print(f'  MPS tensor test: OK  (shape={x.shape})')
"

echo ""
echo "=== Setup complete ==="
echo ""
echo "To run the demo:"
echo "  conda activate ${ENV_NAME}"
echo "  python demo_LVVCP.py \\"
echo "      --load_path=data_and_model_samples/DAVIS2017_scootergray/res_mm1_ep400/model/mm1__ep400_3Cands12ItersModel_p2.ckpt \\"
echo "      --dataset_path=data_and_model_samples/ \\"
echo "      --list_val=data_and_model_samples/DAVIS2017_scootergray/scootergray.txt \\"
echo "      --out_path=out_val/ \\"
echo "      --minimal_output=1 \\"
echo "      --filesaver_type=std"
echo ""
