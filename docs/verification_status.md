# Verification status per feature

Levels: **R** = checked against an independent reference or ground truth;
**S** = behaves as designed on simulated data with known structure;
**D** = determinism / no crash / timing only; **-** = not checked.
"Real" = a real dataset (2026-12 kidney, 44 048 spectra, 2.6 GB). Update this
table whenever a run adds evidence. Last real-data runs: `audit_dataset.py`,
`benchmark_database.py`.

| feature | simulated | real data | evidence / gap |
|---|---|---|---|
| imzML reading (continuous, processed) | R | R | equals pyimzML on 25 random spectra; coordinates unique; load 119 MB/s |
| mean spectrum | R | R | total intensity conserved; memoised (cache tested for invalidation) |
| single ion image | R | R | equals a naive reference |
| targeted extraction (ppm windows) | R | D | equal to per-spectrum reference on simulated data; real: timing only (50 images 1.4 s) |
| mass accuracy of the pipeline | - | R | curated database: median -0.2 ppm, robust SD 0.8 ppm, but error depends on m/z (see benchmark) |
| database loader (.csv, .xlsx) | R | R | 186 real rows read, whitespace cleaned; .xls refused with message |
| normalization (tic, rms, median, peak) | R | D | formulas tested on simulated; real: timing, no zeros created; no ground truth for "correct" |
| noise reduction, hotspot removal | S | D | order of operations tested; effect on real data not validated (no reference) |
| centroiding | S | - | real data are profile mode; centroiding result not compared with vendor peak picking |
| segmentation (pca_kmeans, k-scan, others) | S | D | deterministic with seed; no anatomical ground truth; silhouette is a heuristic |
| spatial patterns / co-localization | S | **-** | thresholds tuned on simulated data; real run used a wrong mask (96 % "tissue"); rim-enhanced real ions fell into "heterogeneous". Needs a tissue mask and labelled examples |
| isotope / adduct checks | R | - | formulas tested; real isotope ratios not compared |
| labelled-isotopologue distributions | - | S | benchmark reports raw MIDs; isobaric interference with other database entries found (e.g. glucose+Cl D7 vs acetyl-tyrosine) |
| mass error map, interference flags | R (known drift / known pairs) | - | per-pixel centroid vs numba kernel vs python fallback equal; not yet run on real data |
| optical registration | S | - | no real optical image tested |
| online database search | S (recorded fixtures) | - | never contacted in tests; PubChem fixture pending |
| multi-dataset / compare | S | - | not run on two real files |
| chat agent (tools, logging, replay, privacy) | S | D | tool layer tested; no live model run recorded |
| GUI (spectrum window etc.) | S (offscreen screenshots) | user feedback | not automated on Windows |

## Gaps that need data, not code
1. Hand-drawn or otherwise trusted tissue mask(s) -> `--roi-mask`.
2. A short list of ions with known anatomical distribution (cortex / medulla /
   pelvis / capsule) to score spatial classes and segmentation.
3. A second section or replicate to estimate section-to-section variance.
4. A paired optical image for registration.

## Anatomy benchmark (tools/benchmark_anatomy.py)

Registers an HE serial section to the MSI grid (silhouette, similarity
transform) and, once regions are painted on the warped HE, scores the
segmentation (ARI, NMI, per-region Dice, border band excluded) and the per-region
enrichment of detected ions. Verified on simulated geometry (recovers scale,
rotation; scoring on a known split). On the real kidney HE thumbnail
(503 x 773 px, no scale) the silhouette registers to the MSI tissue mask with
Dice 0.97; interior agreement (central band, hilum) was checked by eye only.
Colour clustering of the thumbnail does not separate cortex from medulla, so
regions must be painted by a person; they are an approximate reference.

## Label enrichment (tools/label_enrichment.py)

Natural-abundance correction of the deuterated families (`<name>_M<k>`) using
an unlabelled control: empirical Mk/M0 ratios from the control (binomial
theory where the control does not detect the isotopologue), isotopologues with
isobaric background in the control are excluded rather than corrected, forward
substitution, pixel-bootstrap intervals, per-pixel maps. Verified on simulated
pairs with known truth (correction exact for a known pattern; recovery within
1 % absolute; interference flagged). Not yet run on the real labelled /
unlabelled kidney pair. Tracer purity, label loss, and between-sample ion
suppression of absolute signals are not handled (ratios within a sample only).
