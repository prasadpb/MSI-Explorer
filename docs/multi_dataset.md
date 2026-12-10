# Working with several datasets

Load as many imzML files as memory allows: **Load imzML** once per file. Every dataset stays loaded and gets a short tag, the acronym of its file name (`mouse_brain_sagittal_01` -> `MBS01`, `kidney` -> `KIDNEY`, repeated names are numbered).

## What you see

* **Layer names** end with `@TAG`, e.g. `m/z 119.956 - 120.156 @MBS01`, so the m/z stays first. The full dataset name is in the layer metadata and in the tooltips of the dataset selector.
* **Active dataset:** the one the spectrum window, the analysis windows (targeted, segmentation, spatial patterns, registration, online search) and the chat agent use. Change it with the **Dataset** selector in the spectrum window, in **Datasets...**, or simply by selecting one of its image layers in napari.
* Loading a new file **hides** (does not delete) the layers of the other datasets, because all datasets share one coordinate frame; make them visible again if you want to overlay them. Windows opened for another dataset are closed when you switch, so nothing acts on the wrong data. Spectrum markers only follow layers of the active dataset. The spectrum title shows the tag once two datasets are loaded.
* **Datasets...** lists tag, name, spectra, image size, memory and processing; **Rename tag** (max 6 characters) updates all layer names; **Close dataset** removes its layers and frees its memory. Each loaded dataset stays in RAM; large files add up.
* The same file cannot be loaded twice.

## Compare...

Shows the same ions of several datasets side by side.

1. Tick the datasets (at least two) and enter m/z values (or take them from the selected napari layers), tolerance in ppm.
2. **Compare** adds one layer per ion and dataset, optionally arranged in napari's grid (rows = ions, columns = datasets) with the **same contrast limits per ion** (largest 99.5th percentile over the datasets), and fills a table: total, mean and maximum intensity and coverage over the acquired pixels, and the **mass offset** (ppm) of the ion's centroid in each dataset's mean spectrum. An ion outside a dataset's acquired m/z range gives no value and no layer (it is not zero).
3. **Save table (CSV)** also writes a settings file with tolerance, contrast rule, each dataset's normalization and processing, and the warnings.

### Read the warnings

* *Processed differently / no normalization:* intensities of different runs depend on total ion yield (matrix, laser energy, instrument state). Compare intensities only after normalizing every dataset the same way (set pre-processing for each dataset, one after the other: select it, press Execute), or compare spatial patterns.
* *Mass offsets span X ppm:* a calibration difference between runs; if it approaches the tolerance, ions may be cut off by the window.
* *Different image sizes:* the datasets are not aligned or resampled.

## Limits

No alignment, registration between datasets, resampling, merging or joint segmentation. ROI selection and optical registration work on the active dataset only (their layers are not per-dataset tagged). Joint analyses across runs would need a common m/z axis, per-dataset normalization and a batch-effect check; they are not part of this version.
