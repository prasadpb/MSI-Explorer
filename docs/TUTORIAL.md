# Tutorial: the analysis tools

The bundled example (`src/msi_explorer/_tests/data/Example_Processed.imzML`) has only 9 spectra and is meant to check that the installation works, not to demonstrate segmentation. Use your own dataset for the steps below. Every tool states the normalization, mask and tolerance it used; keep them with your results.

## Select a database (once per session)
**Select** opens the database list; `Metabolite_database_ver2` is built in. Your own CSV needs the columns *neutral monoisotopic mass, name, formula* (header optional). Choose polarity (**Charge**) and **Adduct**; the m/z of each entry is the neutral mass plus the adduct. Positive and negative modes are not interchangeable: use the polarity your file was acquired in.

## Extract targeted images
**Extract targeted images** builds ion images for all database entries within your tolerance (ppm for high-resolution data). Ions outside the acquired m/z range are skipped and listed; ions with no signal are not added. The table ranks by total signal and pixel coverage. A high rank is not an identification.

## Segmentation
**Segmentation** groups pixels by their spectra: PCA + k-means, spatially aware Ward (neighbouring pixels are merged preferentially) or NMF. You choose k (a k-scan with silhouette scores is offered; it is a heuristic, not proof of k). The result is a label layer plus marker ions per segment (coverage and effect size). Segments are a data-driven partition; whether they match histology needs your optical image or staining.

## Spatial patterns and co-localization
**Spatial patterns** takes your targeted images or selected layers and describes each: hot-spot, gradient, peripheral, central, segment-specific, diffuse, noise-like, from Moran's I, Gini, plane-fit R2, distance-to-boundary correlation and segment AUC. Borderline calls show their margin. The thresholds are editable; the defaults were set on simulated data only, so check classes on a few ions you know before relying on them. Co-localization uses Pearson or Spearman on the tissue mask (no p-values; the trend-corrected r is reported next to the raw r, because shared gradients inflate correlation).

## Registration (optical image to MSI)
**Registration** loads a photo/scan (PNG/JPG/TIFF). Place at least 3 (affine) or 2 (similarity) landmark pairs; the window shows residuals and the leave-one-out error in MSI pixels and micrometres. Use it to overlay the optical image, to turn optical regions into MSI ROIs (for *Mean spectrum of ROI*), or to project segments onto the optical image (display only). The registration is saved as JSON with the image hash. Non-linear distortion is not corrected.

## Online search (annotation of an m/z)
**Online search** takes the m/z of the active ion layer (or type one), polarity, adduct and ppm tolerance, then queries ChEBI, LIPID MAPS, PubChem and/or your own HMDB/LMDB download (import the XML/CSV/SDF once; it is indexed locally and not redistributed). Candidates are grouped by formula, show ppm error, source, version and retrieval date, and an optional isotope check against your mean or displayed spectrum (consistent / inconsistent / not assessable; it can contradict a formula but never confirm one). Double-click a row to show that ion image; **Export CSV** stores the table with the query record. All hits are putative (MSI level 3-4).

## Typical order
Load, view metadata, pre-process, select database, targeted images, segmentation, patterns/co-localization, registration (if you have an optical image), annotation of the ions that matter, then confirm by orthogonal evidence outside this tool.

## Reporting results
Give: software version (`msi-explorer --version`), normalization and order of operations, noise/hotspot settings, mass tolerance in ppm, polarity and adduct, pixel mask, segmentation method/k/seed, annotation sources with retrieval dates.
