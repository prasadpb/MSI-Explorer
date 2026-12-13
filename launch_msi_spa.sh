#!/usr/bin/env bash
# Start napari with MSI-Spa (env: msi-spa).
# First time: ./install.sh
cd "$(dirname "$0")" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate msi-spa
python launch.py
