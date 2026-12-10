#!/usr/bin/env bash
# One-step installer for macOS/Linux: creates/updates the conda env
# "msi-explorer" (installing Miniforge first if conda is missing) and runs
# the self-check. Log: install.log
set -u
cd "$(dirname "$0")" || exit 1
LOG="$PWD/install.log"
echo "MSI-Explorer install started $(date)" > "$LOG"

if ! command -v conda >/dev/null 2>&1; then
  for base in "$HOME/miniforge3" "$HOME/anaconda3" "$HOME/miniconda3"; do
    [ -f "$base/etc/profile.d/conda.sh" ] && { . "$base/etc/profile.d/conda.sh"; break; }
  done
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "No conda found; installing Miniforge into ~/miniforge3 ..."
  f="Miniforge3-$(uname)-$(uname -m).sh"
  curl -L -o "/tmp/$f" "https://github.com/conda-forge/miniforge/releases/latest/download/$f" >>"$LOG" 2>&1 \
    && bash "/tmp/$f" -b -p "$HOME/miniforge3" >>"$LOG" 2>&1 \
    || { echo "Miniforge install failed (see install.log); install conda manually."; exit 1; }
  . "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
. "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -q '^msi-explorer '; then
  conda env update -n msi-explorer -f environment.yml --prune >>"$LOG" 2>&1
else
  conda env create -f environment.yml >>"$LOG" 2>&1
fi || { echo "Environment creation failed; see install.log"; exit 1; }

conda activate msi-explorer
python -m msi_explorer._cli --check || { echo "Self-check failed; see docs/TROUBLESHOOTING.md"; exit 1; }
echo "Done. Start with ./launch_msi_explorer.sh   (quick start: docs/QUICKSTART.md)"
