# MSI-Explorer quick start

## 1. Install (once, about 10-20 minutes)

**Windows:** unzip the release zip anywhere (not inside "Program Files"), then double-click `INSTALL.bat`.
It installs Miniforge if no conda is found, creates the environment `msi-explorer` (napari, scikit-learn, the plug-in), runs a self-check and puts an **MSI-Explorer** shortcut on your Desktop. Needs internet. Log: `install.log`.

**macOS / Linux:** `./install.sh`

**Already have conda / git?**

    git clone https://github.com/prasadpb/msi-explorer
    cd msi-explorer
    conda env create -f environment.yml

Update later with `git pull` (editable install; no reinstall) or by running `INSTALL.bat` again with a newer zip.

## 2. Start

Desktop shortcut **MSI-Explorer** (or `launch_msi_explorer.bat` / `./launch_msi_explorer.sh`). napari opens with the plug-in docked.
Without the shortcut: `conda activate msi-explorer`, then `msi-explorer`.

## 3. Check the installation

    conda activate msi-explorer
    msi-explorer --check

Every line should say `[ok]`. If not, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md) and send the output with your report.

## 4. First look at your data

1. **Load imzML** (the `.ibd` must sit next to the `.imzML`). For profile data you are asked whether to convert to centroid.
2. **View Metadata**: instrument, polarity, pixel size, number of spectra/pixels and acquired m/z range, as read from the file.
3. Optional pre-processing (**Normalization**, noise reduction, hotspot removal) then **Execute**. The settings you used are recorded in the exported results; state them in your methods.
4. Click in the spectrum window or type a **Target m/z**; double-click a peak to show its ion image.

A tour of the analysis tools is in [TUTORIAL.md](TUTORIAL.md).

## What the tools do not do

Annotations from m/z alone are **putative (MSI level 3-4)**. Isomers and isobars share an m/z; confirmation needs MS/MS, standards or retention time. Pattern classes are descriptive labels from fixed thresholds, not biological conclusions. See [VALIDATION_PLAN.md](VALIDATION_PLAN.md) for what is tested and what is not.

## Privacy

Everything runs locally. The only network access is **Online search**, which sends only m/z-derived masses, formulas and adducts to the databases you tick (never file names or data). Details: [data_sources.md](data_sources.md).
