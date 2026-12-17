# Changelog

## 2.0.5 (2026-12-17)

- Installer: napari and Qt (PyQt6) and MSI-Spa are installed by explicit pip steps after the conda environment (stops with an error if one fails) instead of relying on the `pip:` block of `environment.yml`, which could leave an environment without any Qt binding. `napari[pyqt6]` replaces `napari[all]`.

## 2.0.4 (2026-12-17)

- Windows installer/launcher: `INSTALL.bat` records the exact environment folder (`.msi_spa_env`) and `launch_msi_spa.bat` activates it by path, so machines with several conda installations (Anaconda plus Miniforge) no longer report "environment not found".

## 2.0.3 (2026-12-17)

- CI: tests run on Ubuntu (Python 3.9 and 3.12) and Windows (3.10) with PyQt6; PyQt6 replaces PyQt5 in the `testing` extra; no automatic PyPI publishing.
- Faster `mean_spectrum` (fused merge/bin pass); benchmark tools (`tools/manuscript_benchmarks.py`, `--imzml` option) and `docs/benchmarks.md` with a measured comparison against Cardinal.
- Two napari-canvas widget tests are skipped on GitHub's Windows runner (no OpenGL).

## 2.0.2 (2026-12-13)

- User manual (`docs/MANUAL.md`); in the spectrum window the subtitle "Spectrum explorer" sits on a second row below the heading.

## 2.0.1 (2026-12-13)


- New logo everywhere (panel, README, window icon, desktop shortcut); logo keeps its aspect ratio in the panel; image files are included as package data.

## 2.0.0 (2026-12-13)

- Renamed to MSI-Spa (package `msi_spa`, command `msi-spa`, napari plugin `MSI-Spa`); derived from MSI-Explorer, see README acknowledgements. Existing `MSI-Explorer` installs must be uninstalled first.

- Install: environment.yml now takes compiled dependencies from conda-forge with `numpy<2`; `__version__` follows package metadata; README no longer points to the older PyPI release. Headless suite verified on Python 3.9 with NumPy 1.26.4 and 2.0.2.

### Added / fixed (unreleased)
- Targeted ion images: column `interference` flags duplicates, isomers (same formula) and isobars (within 2 FWHM; resolving power field, empty = 2 x tolerance) in the database list, marker in the layer label; new **Mass error…** window (map layer, histogram, error vs intensity; truncated and weak peaks excluded and counted). Agent tools `mass_error` and `interferences` (toolset 3). Modules `_isobars.py`, `_targeted.mass_error_map`, numba kernel `apex_centroids`.
- Benchmark tissue mask now from the per-pixel count of ions above noise (first two attempts failed on real data).
- Benchmark tool fixes after the first real-data run: robust tissue mask (+ `--roi-mask`, editable mask PNG), prominence replaces the inflated SNR, pixel evidence with noise from side bands, isobaric-neighbour flags (resolving power `--rp`), mass error versus m/z with quadratic fit, D natural-abundance baseline for labelled families. `docs/verification_status.md`.
- `tools/benchmark_database.py`: benchmark a curated ion database against a dataset (detection, ppm error, SNR, background-corrected images, tissue mask, spatial class, labelled isotopologue families); `docs/datasets.md`.
- Speed: whole-dataset mean spectrum memoised on the data store (invalidated when content changes; was recomputed per tool call, ~22 s on 2.6 GB); segment markers use one sparse group-sum (segmentation ~3.5x faster on a 30k-pixel synthetic profile set). GUI true-mean cache now also keyed by processing steps (was stale after noise reduction).
- Databases: `.xlsx` files (first sheet; `pip install "msi-spa[xlsx]"`) can be dropped in the database folder; tabs/stray blanks in cells are cleaned; deuterium (`D`) is accepted in formulas (labelled benchmark databases). Legacy `.xls` gives a clear message.
- Several datasets in one session: short tags (`@TAG`) in layer names, dataset selector, Datasets and Compare windows, per-dataset state (see `docs/multi_dataset.md`).
- Chat agent: `top_peaks` tool (most intense mean-spectrum peaks with coverage); local / OpenAI-compatible provider (Ollama, LM Studio, vLLM, gateways), no key needed locally; privacy banner shows whether the server is local.
- Fixed: targeted ion-image extraction failed with "int() argument must be ... not 'slice'" (PeakStore did not support slices). Regression test added.
- `tools/audit_dataset.py`: automated audit of all headless features on your own imzML files (see `docs/audit.md`).
- Spectrum window: resizable (splitter, scrollable controls); chat window tooltips, setup hints and connection test.
- Spectrum window: window title "napari-MSI", card layout, no truncated buttons, cleaner plot style.
- Metadata summary window and targeted batch ion images.
- Spectrum/ion-image synchronization; multi-window display; selected database shown.
- Segmentation: PCA + k-means, spatially aware Ward, NMF; k scan; marker ions.
- Spatial pattern classification (rule-based and data-driven) and co-localization.
- Optical image co-registration (affine/similarity) with ROI transfer.
- Online annotation search: PubChem, ChEBI, LIPID MAPS, local HMDB/LMDB index; isotope check; provenance for every hit.
- Packaging: `msi-spa` command with `--check`, one-click `INSTALL.bat` / `install.sh`, release zip builder, quick start, tutorial, troubleshooting, validation plan.
- Performance for large datasets: flat typed spectra store, compiled kernels for ion/targeted images, binning, mean spectrum and normalization; background loading; `lxml` dependency; pre-processing always starts from the acquired data (see docs/performance.md).
- Chat agent (optional extra `llm`, Anthropic API): read-only analysis tools over existing code, summaries-only privacy mode with approved image excerpts, number-grounding check, logged and replayable sessions (docs/agent.md).

## 1.0.2
- Last v1 release (PyPI).
