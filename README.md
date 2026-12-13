# MSI-Spa

[![License BSD-3](https://img.shields.io/pypi/l/MSI-Spa.svg?color=green)](https://github.com/prasadpb/MSI-Spa/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/MSI-Spa.svg?color=green)](https://pypi.org/project/MSI-Spa)
[![Python Version](https://img.shields.io/pypi/pyversions/MSI-Spa.svg?color=green)](https://python.org)
[![tests](https://github.com/prasadpb/MSI-Spa/workflows/tests/badge.svg)](https://github.com/prasadpb/MSI-Spa/actions)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/MSI-Spa)](https://napari-hub.org/plugins/MSI-Spa)

# User Manual

The MSI-Spa napari plugin is a powerful tool designed for targeted biochemical annotations in MSI data. This user manual provides a comprehensive guide on how to install, use, and explore the functionalities of the plugin within the napari platform. It covers data import, visualization, mean intensity calculation, region of interest (ROI) analysis, annotation with selected databases and pre-processing such as noise reduction and normalization. 

[MSI-Spa] 
 
## Quick start

**Windows:** unzip the release zip, double-click `INSTALL.bat` (sets up everything, incl. a Desktop shortcut), then start **MSI-Spa** from the shortcut.
**macOS/Linux:** `./install.sh`, then `./launch_msi_spa.sh`.
**With conda and git:** `git clone`, `conda env create -f environment.yml`, `conda activate msi-spa`, `msi-spa`.

Check an installation with `msi-spa --check`. Update with `git pull`.

Guides: [Quick start](docs/QUICKSTART.md) | [Tutorial](docs/TUTORIAL.md) | [Troubleshooting](docs/TROUBLESHOOTING.md) | [Chat agent](docs/agent.md) | [Several datasets](docs/multi_dataset.md) | [Audit on your data](docs/audit.md) | [Validation plan](docs/VALIDATION_PLAN.md) | [Data sources](docs/data_sources.md) | [Changelog](CHANGELOG.md)

Maintainers: `python tools/build_release.py` builds `dist/MSI-Spa-<version>.zip` from the committed tree. Headless tests: `QT_QPA_PLATFORM=offscreen pytest src/msi_spa/_tests`.

## Analysis tools

- **Extract targeted images**: ion images for all ions of the selected database(s).
- **Segmentation**: PCA + k-means, spatially-aware Ward, NMF (descriptive; k is your choice).
- **Spatial patterns**: rule-based pattern classes (hot-spot, gradient, peripheral, central, segment-specific, diffuse, noise-like) with editable thresholds, data-driven ion groups, and co-localization (Pearson/Spearman, no p-values, trend-corrected r reported). Classes are descriptive, not biological conclusions. Results go to per-class napari layers and a sortable table (CSV/npz export).
- **Registration**: landmark-based registration (affine or similarity) of an optical image (PNG/JPG/TIFF) to the MSI grid, with fit residuals and leave-one-out error in MSI pixels and um; overlay in napari, optical regions mapped to the MSI ROI (feeds *Mean spectrum of ROI*), and overlay export at optical resolution (display only). The registration is saved as JSON.
- **Chat agent** (optional, `pip install "msi-spa[llm]"`, needs your own Anthropic API key): ask for analyses in plain language; it calls the tools above, cannot change data, sends summaries only by default and exports a replayable script. See `docs/agent.md`.
- **Several datasets** in one session: short `@TAG` in layer names, dataset selector, side-by-side comparison of the same ions with shared contrast and a statistics table. See `docs/multi_dataset.md`.
- **Online search**: candidates for an m/z from PubChem, ChEBI, LIPID MAPS and a local HMDB/LMDB index you import yourself, with polarity/adduct, ppm tolerance, an optional isotope-pattern check against your spectrum, and source/version/date for every hit. Results are putative annotations (MSI level 3-4), never identifications. See `docs/data_sources.md`.

## Installation

Install from this repository (not yet on PyPI) into a **fresh** environment (mixing a new NumPy with older compiled packages causes the "module compiled using NumPy 1.x cannot be run in NumPy 2" error):

```bash
git clone https://github.com/prasadpb/MSI-Spa.git
cd MSI-Spa
conda env create -f environment.yml
conda activate msi-spa
msi-spa --check
```

Without git: `pip install "git+https://github.com/prasadpb/MSI-Spa.git"` inside a new environment (`python>=3.9`, `numpy<2` first). Check which copy runs with `pip show msi-spa` and `python -c "import msi_spa; print(msi_spa.__version__, msi_spa.__file__)"`; the version must start with 2.

## Usage
Start napari from the console with:

    napari

Navigate to `Plugins -> MSI-Spa (MSI-Spa)`
![Plugin](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/104718fa-227e-4117-9b52-f674a265d218)

### 1. Uploading and visualization of mass spectrometry imaging data
- Select imzml file using `Load imzML`.
- Metadata can be checked by `View Metadata`.
![Uploading MSI data_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/a4783643-cf8e-4c68-af8e-03f264a48573)

![Visualization of MSI data_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/5e37c375-d430-419a-9038-9980e858c482)


####
Upon uploading profile mode data, a pop-up appears prompting you to convert it to centroid mode.
Selecting `Yes` converts the data, while `No` keeps it in its original profile format.

![profile_centroid](https://github.com/nmmtsaw/MSI-Spa-Manual/assets/127961719/5eecf5c2-e9b5-45da-a620-6dfaad058faf)

### 2. Calculating mean (average) intensity
- To calculate the mean spectrum, click on `Show true mean spectrum`.
- Clicking `Show image` will create an image view of the currently plotted data
- To export the plotted data as .csv file, click `Export spectrum data`.
- To save the spectrum plot as image, click `Export spectrum plot`.

![Calculating mean spectrum](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/2e921e00-75cf-4925-a9de-01d093277a06)

![Calculating mean spectrum_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/19a713e3-a9ff-4e0c-be6b-545fb29991c6)


#### 2.1. Calculating mean (average) intensity of selected m/z value
To focus on a specific m/z value, zoom in on the spectrum plot. The figure will be as
shown as below.
![Calculating mean spectrum specific mz_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/ba47080a-f439-4dc2-96b9-1f82ee5acbc3)

It is recommended to use `Multi` panel view.
The image can be displayed by `Show image` and the data can be exported as `.csv` file by using `Export spectrum data`.

### 3. Pre-processing
The pre-processing capabilities of MSI-Spa enhance data quality and prepare MSI data for downstream analysis. Pre-processing steps involve: 


#### (a) Noise reduction
Users can choose their desired level of noise reduction (shown as a percentage) for their experiment. 

![Noise reduction_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/9ce5e428-fe46-4f5f-a53f-7186c9f5ca8c)

#### (b) Normalization
The normalization methods that the user can apply are 
- Total ion current (TIC)
- Root mean square (RMS)
- Medium
- Reference peak (or internal standard)

![normalization_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/972b30af-8425-46e4-bb54-705df52c725a)

#### (c) Hotspot removal
Hotspot removal can also be applied using a default threshold of 99.99%.
![hotspot removal_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/c9d279fa-d03b-499d-857d-6953ba7ea253)


After pre-processing steps are chosen, click `Execute` and `Show true mean spectrum` to calculate the mean intensity.

The figure shows the spectrum and image of the TIC normalization with 3% noise reduction and hotspot removal for the 99.9% quantile.
![pre-processed_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/d1068382-f6e2-4af9-9c5b-949fb87ac90c)


### 4. Database
To use the database search, click on `Select` and a pop-up window will appear. There,
select `Metabolite_database_ver2`, which is a built-in database, and click `Confirm`.

![Database](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/928fa260-196e-4034-8ddd-0944c751c77e)

The features of the database function are
1. Charge (neutral, positive or negative)
2. Adduct (based on the charge chosen)
3. Range of the m/z value for the image display
4. custom search with molecule name or m/z value

![Database_search](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/ca7d943a-1b6b-4cba-bf4d-934ee574cc61)

Users can customize the database with exact mass, molecule name, or molecular formula. The format should be as shown in the table (columns: m/z, name, formula or description). A header row is optional and is ignored; empty lines are skipped, and rows whose first column is not a number are skipped with a message.

Exact mass | Molecule name | Molecula formula
------- | -------- | --------
176.0950 | Cotinine | C10H12N2O
174.1117 | Arginine | C6H14N4O2
244.0881 | Biotin | C10H16N2O3S

### 5. Region of interest (ROI) selection
- To select the ROI, click on `Select ROI for mean spectrum`. Adjust the brush size and label color. You can fill the area by using paint icon. 
- Then click on the `Calculate ROI mean spectrum`.
- You can export as `.csv` file by using `Export spectrum data`.
- If one m/z is needed, just zoom-in the spectrum plot window and export.
- Before selecting the second ROI, remove the first selected area by using eraser or label 0.

![ROI selection_v1](https://github.com/nmmtsaw/MSI-Explorer_User-Manual/assets/127961719/e79ca007-a0b5-4ba7-8cea-ae5e8ad6dd7d)


## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

## License

Distributed under the terms of the [BSD-3] license,
"MSI-Spa" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[napari]: https://github.com/napari/napari
[Cookiecutter]: https://github.com/audreyr/cookiecutter
[@napari]: https://github.com/napari
[MIT]: http://opensource.org/licenses/MIT
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[GNU LGPL v3.0]: http://www.gnu.org/licenses/lgpl-3.0.txt
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[Mozilla Public License 2.0]: https://www.mozilla.org/media/MPL/2.0/index.txt
[cookiecutter-napari-plugin]: https://github.com/napari/cookiecutter-napari-plugin

[file an issue]: https://github.com/prasadpb/MSI-Spa/issues

[napari]: https://github.com/napari/napari
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/


## Origin and acknowledgements

MSI-Spa is derived from [MSI-Explorer](https://github.com/MMV-Lab/MSI-Explorer) (BSD-3-Clause) by Lennart Kowitz and Peter Lampen, MMV-Lab. The imzML loading, spectrum/ion-image windows, database annotation and metadata windows build on their code. All later additions (targeted extraction, segmentation, spatial patterns, registration, online search, performance engine, chat agent, audit and benchmark tools) are new in MSI-Spa. The original authors are not responsible for MSI-Spa and do not endorse it. If you use MSI-Spa, please also cite the original MSI-Explorer; see `CITATION.cff`.
