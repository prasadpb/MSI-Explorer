# Changelog

## 2.0.0a1 (unreleased)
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
