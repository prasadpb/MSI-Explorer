#!/usr/bin/env bash
# Start napari with MSI-Explorer (env: msi-explorer).
# Create the env once with: conda env create -f environment.yml
cd "$(dirname "$0")" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate msi-explorer
python launch.py
