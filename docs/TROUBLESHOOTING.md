# Troubleshooting

First run `msi-spa --check` inside the `msi-spa` environment and read the `[FAIL]` lines. Report problems at https://github.com/prasadpb/msi-spa/issues with the check output and, for installs, `install.log`.

## Installation

| Symptom | Cause / fix |
|---|---|
| `INSTALL.bat` closes immediately or "not recognized" | Unzip first (do not run inside the zip). Avoid folders with unusual characters or "Program Files". |
| Could not download Miniforge | No internet, proxy or firewall. Install Miniforge or Anaconda manually, then run `INSTALL.bat` again. |
| Environment creation fails / very slow | Check internet and disk space (about 5 GB). Behind a proxy set `HTTPS_PROXY` first. Read the last lines of `install.log`. Run the installer again; it resumes. |
| `Could not find conda` when starting | Run `INSTALL.bat`, or start an Anaconda/Miniforge Prompt and run `conda activate msi-spa` then `msi-spa`. |
| Desktop shortcut missing | Double-click `launch_msi_spa.bat` in the MSI-Spa folder. |
| `napari requires Qt >= 6.7.0, but PyQt5` (or similar Qt message) | Mixed Qt packages in the env. Recreate it: `conda env remove -n msi-spa`, then run `INSTALL.bat` again. Do not `pip install` Qt packages by hand. |
| After `git pull` something fails to import | `conda activate msi-spa`, then `pip install -e .` in the repository folder. |
| Plug-in not listed in napari | Use `msi-spa`, or `Plugins > MSI-Spa`. Check that `msi-spa --check` shows `MSI-Spa` and `napari` as ok. |

## Loading data

| Symptom | Cause / fix |
|---|---|
| Load fails | The `.ibd` file must be next to the `.imzML` with the same base name. |
| Profile-mode pop-up | Choose Yes to convert to centroid (needed for peak-based tools) or No to keep profile data. |
| Large files are slow or run out of memory | Close other layers; work on a cropped file; use a 64-bit machine with enough RAM for all spectra. |

## Database and ion images

| Symptom | Cause / fix |
|---|---|
| Custom database not loaded | Columns: mass, name, formula (header optional). Rows with a non-numeric mass are skipped with a message; use a dot as decimal separator. |
| Ion image or red line does not appear for an m/z | The m/z is outside the acquired range (see View Metadata), or no signal within the tolerance. |
| Positive and negative results look wrong | Check polarity and adduct against the acquisition. |

## Online search

| Symptom | Cause / fix |
|---|---|
| A source is listed as "Not available" | Network, proxy or the service is down; the other sources still work. Retry later; use the cache toggle to repeat an earlier query. |
| Corporate proxy / firewall | Allow `pubchem.ncbi.nlm.nih.gov`, `www.ebi.ac.uk`, `www.lipidmaps.org` and `lipidmaps.org`. |
| PubChem returns "blacklist" / HTTP 503 | PubChem blocks addresses that send too many requests; wait and retry. Other sources are unaffected. |
| LIPID MAPS skipped for an adduct | It supports only M+H, M+Na, M+K, M+NH4, M-H, M+2H. |
| ChEBI shows fewer hits than "total" | Results are capped at 100 per query; narrow the ppm tolerance. |
| HMDB import slow | The XML is large; the index is built once and reused. Download the file from the HMDB site under its terms; it is never bundled. |

## Interpretation

| Question | Answer |
|---|---|
| Is a hit an identification? | No. Mass-only matches are putative (MSI level 3-4); isomers share m/z. |
| Why is a class "borderline"? | The deciding descriptor is within the margin shown of its threshold. Check the image. |
| Segmentation changes with k or seed | Expected; state k, method and seed, and check stability yourself. |
