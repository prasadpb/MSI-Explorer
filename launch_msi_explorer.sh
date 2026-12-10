#!/usr/bin/env bash
# Start napari with MSI-Explorer (env: msi-explorer).
# First time: ./install.sh
cd "$(dirname "$0")" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate msi-explorer
python launch.py
