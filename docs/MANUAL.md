# MSI-Spa user manual (version 2)

MSI-Spa ("napari-MSI Spatial Explorer") is a napari plug-in for MALDI mass spectrometry imaging (imzML). It loads datasets, pre-processes them, extracts ion images for a database of targets, segments tissue by spectra, classifies spatial patterns, registers an optical image, searches online databases for an m/z, and offers an optional chat assistant. It is derived from MSI-Explorer (MMV-Lab, BSD-3-Clause); see the README for credits.

**Scope and status.** MSI-Spa is research software. Annotations from m/z alone are putative (MSI level 3-4). Spatial classes and segments are descriptive. What has been checked against independent references and what has not is listed in [verification_status.md](verification_status.md); the acceptance criteria in [VALIDATION_PLAN.md](VALIDATION_PLAN.md) are not yet signed off. Check results on your own data before drawing conclusions.

Contents: 1 Install | 2 Start | 3 Interface | 4 Load and inspect | 5 Spectrum and ion images | 6 Pre-processing | 7 Database and targeted images | 8 Segmentation | 9 Spatial patterns and co-localization | 10 Registration | 11 Online search | 12 Several datasets | 13 Chat agent | 14 Check on your own data | 15 Reporting results | 16 Troubleshooting

---

## 1. Install

Requirements: Windows, macOS or Linux, 64-bit, Python 3.9 or newer (the installer provides it), about 5 GB free disk, internet for the first install. RAM: plan for roughly 2 to 3 times the size of an imzML file per loaded dataset (see [performance.md](performance.md)).

Use a **new** conda environment. Mixing an older environment with new packages causes errors such as "module compiled using NumPy 1.x cannot be run in NumPy 2".

```bash
git clone https://github.com/prasadpb/MSI-Spa.git
cd MSI-Spa
conda env create -f environment.yml
conda activate msi-spa
msi-spa --check
```

Every line of `msi-spa --check` should read `[ok]`. Windows users without git can unzip the release zip and double-click `INSTALL.bat`, which installs Miniforge if needed, creates the environment and puts an **MSI-Spa** shortcut on the Desktop. Update an editable install with `git pull`.

Optional extras: `pip install "msi-spa[llm]"` (chat agent), `pip install "msi-spa[xlsx]"` (Excel databases), `pip install "msi-spa[anatomy]"` (histology benchmark tool).

## 2. Start

* Double-click `launch_msi_spa.bat` (Windows) or the Desktop shortcut; `./launch_msi_spa.sh` on macOS/Linux. If something fails the console stays open and details go to `launch.log`.
* Or: `conda activate msi-spa`, then `msi-spa`.
* Or start napari and choose `Plugins > MSI-Spa`.

## 3. Interface

![Plug-in panel](img/01_plugin_start.png)

The **side panel** (docked in napari) loads files and holds pre-processing. The **spectrum window** (heading "napari-MSI Spatial Explorer", below it "Spectrum explorer") is a separate window with the spectrum plot, the target m/z field, mean-spectrum and ROI tools, and the buttons for the analysis windows.

![Spectrum window](img/02_spectrum_window.png)

Ion images appear as napari image layers named `m/z <range> @TAG`. Everything the tools compute is tied to the **active dataset** (section 12).

## 4. Load and inspect

1. **Load imzML.** The `.ibd` file must be in the same folder with the same base name. Reading runs in the background; large files take from seconds to minutes depending on the disk.
2. **Profile data:** if the file is in profile mode you are asked whether to convert it to centroid mode. Peak-based tools need centroids; choose No to keep the profile data. The conversion is not compared with vendor peak picking (see verification status).
3. **View Metadata** shows what is stored in the file: instrument, polarity, pixel size, number of spectra, image size and acquired m/z range. Check polarity and the m/z range against your acquisition record; wrong metadata gives wrong images (a mismatch of image size produces a "Metadata error" message).

Conventions: x is the column and y the row; imzML coordinates are 1-based.

## 5. Spectrum and ion images

* Click in the spectrum plot or type a **Target m/z** with a tolerance (± value, unit Da or ppm; use **ppm** for high-resolution data) and press **Show**. **Show image** displays the ion image of the current m/z window.
* **Show true mean spectrum** averages all pixels. **Select ROI for mean spectrum**: paint a region in the napari label layer, then **Calculate mean spectrum for ROI**. Remove a previous ROI with the eraser or label 0 before painting the next.
* **Export spectrum data** (CSV) and **Export spectrum plot** (image) save what is plotted. Zoom the plot first to export a single m/z window.
* The **Plot style** selector changes how the spectrum is drawn; **Reset** returns to the full range.

The panel switch **Multi** (default) adds every new ion image as an extra napari layer; **Single Panel_view** replaces the previous one.

## 6. Pre-processing

Pre-processing is applied in a fixed order and never changes the acquired data; **Execute** always restarts from the acquired spectra, so repeating it does not accumulate.

1. **Noise reduction** (percentile, default 0.01 %): non-zero intensities below the percentile of the acquired non-zero intensities are set to zero.
2. **Normalization:** `original` (none), `tic` (divides by the mean of the non-zero intensities of a spectrum), `rms` and `median` (of the non-zero intensities), or `peak` (reference peak: 100 divided by the maximum within a window around the reference m/z; enter the reference m/z). Zeros stay zero. Spectra without usable signal are set to zero and counted; a warning states how many.
3. **Hotspot removal** (percentile, default 99.99 %): intensities above the percentile are **capped** at that value (not deleted).

The order and parameters are recorded with the data and in exported results; state them in your methods. Intensities of different runs are comparable only after the same normalization, and normalization does not remove matrix or ion-suppression effects.

## 7. Database and targeted images

**Select** opens the database dialog. `Metabolite_database_ver2` is built in. A custom CSV (or xlsx with the extra installed) needs the columns neutral monoisotopic mass, name, formula (header optional; rows with a non-numeric mass are skipped with a message; decimal point).

Choose **Charge** (positive or negative) and **Adduct**. The expected m/z is the neutral mass plus the adduct. Use the polarity of your acquisition; positive and negative results are not interchangeable.

**Extract targeted images** builds an ion image for every database entry within your ppm tolerance. Entries outside the acquired m/z range are skipped and listed; entries without signal are not added. The table is ranked by total signal and pixel coverage. A high rank is not an identification: isomers and isobars share an m/z. The window also offers an isobar flag (neighbours within the resolving power) and a mass-error view (per-pixel error of an ion; a large or position-dependent error argues against the match).

## 8. Segmentation

**Segmentation** groups pixels by their spectra: PCA + k-means, spatially aware Ward clustering, or NMF. You choose k and a seed. A k scan with silhouette scores is offered; it is a heuristic, not proof of the right k. Results: a label layer, segment sizes and marker ions per segment (coverage and effect size). Segments are a data-driven partition; whether they match histology needs an optical image or staining (section 10). Report method, k, seed and normalization.

## 9. Spatial patterns and co-localization

**Spatial patterns** describes each selected or extracted ion image as hot-spot, gradient, peripheral, central, segment-specific, diffuse or noise-like, from Moran's I, Gini, plane-fit R², distance-to-boundary correlation and segment AUC. A borderline call shows its margin to the threshold. Thresholds are editable. **The defaults were tuned on simulated data only**: check the classes on a few ions whose distribution you know before relying on them, and make sure the tissue mask is right (a mask that includes background changes every metric).

**Co-localization** uses Pearson or Spearman correlation on the tissue mask (no p-values). The trend-corrected r is reported next to the raw r, because a shared gradient inflates correlation. State the normalization and the mask with any co-localization result. Results go to per-class napari layers and a sortable table (CSV/npz export). Classes are descriptions, not biological conclusions.

## 10. Registration

**Registration** aligns an optical image (PNG, JPG or TIFF) to the MSI grid by landmarks: at least 3 pairs for an affine, 2 for a similarity transform. The window shows residuals and the leave-one-out error in MSI pixels and micrometres. Use it to overlay the image, to turn optical regions into MSI ROIs (for the ROI mean spectrum), or to project segments onto the image (display only). The registration is saved as JSON with the image hash. Non-linear distortion (section deformation) is not corrected, so inspect the residuals.

## 11. Online search

**Online search** takes the m/z of the active ion layer (or a typed value), polarity, adduct and ppm tolerance and queries ChEBI, LIPID MAPS, PubChem and/or your own local HMDB/LMDB index (import the file once; it is indexed locally and not redistributed). Candidates are grouped by formula with ppm error, source, source version and retrieval date. The optional isotope check against your spectrum reports consistent, inconsistent or not assessable; it can contradict a formula but never confirm one. Double-click a row to show the ion image; **Export CSV** stores the table with the query. Every hit is **putative (MSI level 3-4)**; confirm with MS/MS, a standard or retention time. Only masses, formulas and adducts are sent to the services, never file names or data. Terms of each source: [data_sources.md](data_sources.md).

## 12. Several datasets

You can load several files in one session; each gets a short tag shown in layer names (`@TAG`). **Datasets...** lists, renames and closes datasets; **Compare...** shows the same ions of several datasets side by side with shared contrast and a statistics table, and warns about different processing, mass offsets and image sizes. There is no alignment or joint analysis across runs. Details and limits: [multi_dataset.md](multi_dataset.md).

## 13. Chat agent (optional)

The **Chat agent** runs the analyses above from plain-language requests and reports only what tool calls return. Every call is logged and can be exported as a replayable script. By default only summaries (counts, m/z values, descriptors) are sent to the provider, never spectra or pixels. It needs your own Anthropic API key or a local model server (Ollama). It cannot change your data. Setup, privacy and limits: [agent.md](agent.md). Check every number against the tool lines it shows.

## 14. Check on your own data

Before relying on a new dataset type, run the automated audit and the database benchmark described in [audit.md](audit.md); they compare features with independent references and write a report with counts and timings but no file names. The tools under `tools/` (audit, database benchmark, anatomy benchmark with a registered histology image, label enrichment for deuterated tracers) are for validation and are not needed for routine use. Keep real datasets and reports out of git.

## 15. Reporting results

Give: software version (`msi-spa --version`), pre-processing and its order, noise and hotspot settings, mass tolerance in ppm, polarity and adduct, pixel mask, segmentation method, k and seed, normalization used for spatial metrics, and annotation sources with retrieval dates. Describe annotations as putative unless confirmed by orthogonal evidence. Cite MSI-Spa (`CITATION.cff`) and the original MSI-Explorer.

## 16. Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md). Start with `msi-spa --check`. Report problems at https://github.com/prasadpb/MSI-Spa/issues with the check output, your operating system and, for crashes, `launch.log`.
