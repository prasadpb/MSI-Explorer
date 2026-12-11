# Changelog

## 2.0.0a1 (unreleased)

### Added / fixed (unreleased)
- Benchmark tool fixes after the first real-data run: robust tissue mask (+ `--roi-mask`, editable mask PNG), prominence replaces the inflated SNR, pixel evidence with noise from side bands, isobaric-neighbour flags (resolving power `--rp`), mass error versus m/z with quadratic fit, D natural-abundance baseline for labelled families. `docs/verification_status.md`.
- `tools/benchmark_database.py`: benchmark a curated ion database against a dataset (detection, ppm error, SNR, background-corrected images, tissue mask, spatial class, labelled isotopologue families); `docs/datasets.md`.
- Speed: whole-dataset mean spectrum memoised on the data store (invalidated when content changes; was recomputed per tool call, ~22 s on 2.6 GB); segment markers use one sparse group-sum (segmentation ~3.5x faster on a 30k-pixel synthetic profile set). GUI true-mean cache now also keyed by processing steps (was stale after noise reduction).
- Databases: `.xlsx` files (first sheet; `pip install "msi-explorer[xlsx]"`) can be dropped in the database folder; tabs/stray blanks in cells are cleaned; deuterium (`D`) is accepted in formulas (labelled benchmark databases). Legacy `.xls` gives a clear message.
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
- Packaging: `msi-explorer` command with `--check`, one-click `INSTALL.bat` / `install.sh`, release zip builder, quick start, tutorial, troubleshooting, validation plan.
- Performance for large datasets: flat typed spectra store, compiled kernels for ion/targeted images, binning, mean spectrum and normalization; background loading; `lxml` dependency; pre-processing always starts from the acquired data (see docs/performance.md).
- Chat agent (optional extra `llm`, Anthropic API): read-only analysis tools over existing code, summaries-only privacy mode with approved image excerpts, number-grounding check, logged and replayable sessions (docs/agent.md).

## 1.0.2
- Last v1 release (PyPI).
