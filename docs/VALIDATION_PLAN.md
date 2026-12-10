# MSI-Explorer validation plan

Status: **DRAFT, awaiting sign-off** (see the sign-off table at the end).
Scope: acceptance criteria for every v2 feature and for the planned LLM chat agent. The agent is not implemented until this document is signed off.

## 0. Principles

1. **Observation, interpretation, hypothesis, conclusion are kept apart** in every output (UI, exports, agent text).
2. **Mass-only annotations are putative (MSI level 3-4).** No output says "identified" or "confirmed" without orthogonal evidence (MS/MS, standard, RT).
3. **Every result records its context:** normalization type and order of operations, pixel mask, mass tolerance in ppm (Da only for low-resolution data), polarity, adduct, random seed, software version.
4. **No silent data loss:** dropped pixels, peaks or spectra are counted and logged.
5. **Tests are offline and deterministic:** bundled example data or simulated data; recorded fixtures for databases; fixed seeds.
6. **Three evidence tiers**, stated per item below:
   - **A - automated:** a unit test in `src/msi_explorer/_tests/` with a pass criterion that can fail.
   - **U - user-tested:** checked by the user in napari on real data (Windows), no automated proof.
   - **O - open:** not yet validated; stated as a limitation.

Automated tests run headless: `QT_API=pyqt6 QT_QPA_PLATFORM=offscreen pytest src/msi_explorer/_tests`. The two napari-viewer GUI tests (`test_widget.py`) need a real display and are not part of the headless suite.

## 1. Features already implemented

### 1.1 Dataset metadata and summary
| Criterion | Tier |
|---|---|
| Summary fields (instrument, polarity, scan range, pixel size, n spectra, n pixels) match the imzML header of the bundled example | A |
| Missing metadata is reported as "not available", never guessed | A |
| Display in the metadata window on real instrument files (Bruker/Thermo exports) | U |

### 1.2 Targeted ion images
| Criterion | Tier |
|---|---|
| Image intensity equals a direct sum over the same ppm/Da window on simulated spectra | A |
| m/z outside the acquired range is skipped with an explicit message; empty ions are not added | A |
| Ranking (total, coverage) reproducible; table lists adduct and tolerance | A |
| Open: TIC normalization currently divides by the mean of nonzero intensities (not the sum); documented, not changed | O |

### 1.2b Performance engine (flat spectra store)
| Criterion | Tier |
|---|---|
| Loader reproduces every spectrum of pyimzML `getspectrum` exactly (processed/continuous, float32/float64) | A |
| Ion images equal pyimzML `getionimage`; targeted images, binning and mean/ROI mean equal the list-based reference implementations | A |
| Normalization (TIC, RMS, median, peak), noise reduction and hotspot removal equal hand-computed references; repeating noise reduction does not accumulate; acquired data are never modified | A |
| Benchmark on synthetic data (`tools/benchmark_performance.py`, results in `docs/performance.md`) | A |
| Timing and memory on a real >2 GB dataset on the user's Windows machine; ion image identical to the previous version | U |
| Open: float32 data are processed as float32 (differences from float64 in the last digits); datasets larger than RAM are not supported | O |

### 1.3 Segmentation (PCA+k-means, spatially aware Ward, NMF)
| Criterion | Tier |
|---|---|
| Recovers planted regions of simulated data (adjusted Rand index above the test threshold) for all three methods | A |
| Same seed gives identical labels; different seeds reported | A |
| Pixel counts per segment sum to the number of pixels used; excluded pixels are counted | A |
| NMF non-convergence is reported, not hidden | A |
| Marker ions per segment come with coverage and effect size, not a p-value claim | A |
| Biological plausibility of segments on real tissue | U |
| Open: k selection (silhouette scan) is a heuristic; no stability analysis across subsamples | O |

### 1.4 Spatial patterns and co-localization
| Criterion | Tier |
|---|---|
| Descriptors (Moran's I, Gini, plane-fit R2, boundary-distance correlation, segment AUC/share) on simulated images with known pattern (hot spot, gradient, edge/rim, segment-specific, diffuse, noise) give the expected class | A |
| Borderline calls carry the margin to the deciding threshold | A |
| Co-localization states metric (Pearson/Spearman), normalization, clipping and mask; trend-corrected correlation reported next to raw | A |
| Open: **thresholds were set on simulated data only** (`DEFAULT_THRESHOLDS` in `_patterns.py`) and are descriptive, not biological conclusions; real-data calibration pending | O |
| Open: precedence rule gradient-before-segment can mislabel segment-specific ions with a gradient | O |
| Usefulness of classes on real data | U |

### 1.5 Optical image co-registration
| Criterion | Tier |
|---|---|
| Fit recovers a known affine/similarity transform from noisy simulated fiducials; reports fiducial residuals and leave-one-out error | A |
| Fewer than the minimum points, collinear points or reflections are rejected with a message | A |
| Round trip optical -> MSI -> optical within sub-pixel tolerance; ROI -> MSI pixel mask area matches the geometric area (disc test) | A |
| Registration saved with file hash and parameters; reloaded identically | A |
| Layer alignment in napari (half-pixel offset convention) | U |
| Open: no non-linear distortion correction; accuracy limited by user point placement | O |

### 1.6 Online database search and annotation
| Criterion | Tier |
|---|---|
| Adduct arithmetic equals the previous GUI arithmetic for every listed adduct (regression test) | A |
| Formula mass, DBE, enumeration recover known formulas (glucose, simvastatin, ATP) within tolerance | A |
| Isotope pattern matches hand-computed values; check reports consistent / inconsistent / not assessable and cannot confirm a formula | A |
| Source parsers run on recorded ChEBI and LIPID MAPS responses; malformed, empty and error responses handled | A |
| Retries/backoff, cache hit without network, blocked-socket fixture proves tests are offline | A |
| Every candidate carries source, source version, retrieval date, ppm error, adduct, polarity and evidence level | A |
| Wording: no "identified" in output | A |
| ChEBI and LIPID MAPS live behaviour | U (and recorded once 2026-12-10) |
| PubChem live behaviour (adapter verified on synthetic responses only until recorded from a user machine) | U / O |
| Open: LIPID MAPS accepts only M+H, M+Na, M+K, M+NH4, M-H, M+2H; ChEBI results capped at 100 per query; PubChem enumerates at most 10 formulas | O |

## 2. LLM chat agent (to be implemented after sign-off)

Design decisions already agreed: Anthropic API behind a provider interface; key from `ANTHROPIC_API_KEY` or entered per session (memory only); read-only analysis tools that wrap existing headless functions; privacy mode "summaries only" by default.

| # | Acceptance criterion | Tier |
|---|---|---|
| L1 | **Tools equal direct calls:** each tool returns the same numbers as calling the underlying function with the same arguments on simulated data | A |
| L2 | **Invalid input** (negative ppm, unknown adduct, k out of range, too many targets, unknown result id) returns an error object to the model; no exception escapes; per-turn caps on calls and sizes enforced | A |
| L3 | **Privacy:** a canary array planted in every result type never appears in any message sent to the provider, in either mode; image excerpts (max 32x32) only after explicit opt-in and approval | A |
| L4 | **Key hygiene:** the API key never appears in logs, transcript, exported script or error messages | A |
| L5 | **Grounding:** numbers in a final answer that match no tool result and no number in the user's message are flagged "not returned by any tool"; correct numbers pass (rounding tolerance tested) | A |
| L6 | **Logging and replay:** every tool call is logged (time, tool, arguments, result hash, versions, seeds, model name); the exported script, run without any LLM, reproduces identical result hashes | A |
| L7 | **Agent loop:** multi-step tool chains, step cap, tool error recovery, unknown tool name, user cancel between steps (scripted fake provider) | A |
| L8 | **Wording:** system prompt and tool summaries contain no "identified"/"confirmed"; annotations are labelled putative (MSI level 3-4); normalization, mask, tolerance, adduct and polarity are present in every relevant summary | A |
| L9 | **No network** except the existing annotation tool to the whitelisted public hosts, sending only masses, formulas and adducts | A |
| L10 | Real-model behaviour (Anthropic API or a local Ollama model): the model chooses sensible tools and parameters, relays caveats, does not invent values (manual smoke test with the user's key, `tools/agent_smoke.py`) | U |
| L11 | Interpretation quality: the model may still draw wrong or over-strong conclusions from correct numbers; the grounding check cannot detect this | O |

Agent limits stated to users: summaries (counts, m/z, ppm, descriptors) still go to the provider; the agent adds nothing to the viewer and writes no files in this version except user-initiated export of the session script and transcript.

## 2b. Several datasets in one session (comparison, option 1)

Scope agreed with the user: every layer carries its dataset (short tag in the name, full name in metadata), loading a second file keeps the first, and the same ions can be compared across datasets. Not in scope: alignment, resampling, merging or joint analysis of datasets.

| # | Acceptance criterion | Tier |
|---|---|---|
| M1 | **Tags:** acronyms of file names are short (<= 6 characters), unique, editable; invalid or duplicate tags are refused; renaming updates layer names and metadata | A |
| M2 | **Layers:** ion images, targeted, segmentation and pattern layers are named `<what> @TAG` and carry `dataset`/`dataset_name` metadata; replacing a layer only replaces that dataset's layer | A |
| M3 | **No stale layers:** a new dataset hides (does not delete) the previous layers; selecting a layer of another dataset activates that dataset; spectrum markers use only the active dataset's layers; windows opened for another dataset are closed | A |
| M4 | **Per dataset state:** display scale factor and cached mean spectra are per dataset; closing a dataset removes its layers and frees its memory; loading the same file twice is refused | A |
| M5 | **Compare values equal the single-dataset functions;** ions outside a dataset's acquired range give no value (not zero) and no layer; shared contrast limits per ion | A |
| M6 | **Compare warnings:** differing processing/normalization, no normalization, mass-offset spread above half the tolerance, different image sizes, ions outside the range | A |
| M7 | **Real data:** the same ions of two real datasets give sensible tables and layers; memory with two large datasets is acceptable | U |
| M8 | **Limits stated:** ROI and registration work on the active dataset only; datasets are not aligned; intensity comparison needs identical processing | O |

## 3. Datasets

Real benchmark datasets are not stored in git; they are listed in `docs/datasets.md` (to be created when the first one is chosen). Until then, real-data validation is limited to the user's own acquisitions, which are described in the sign-off notes rather than committed.

## 4. Reporting

Each release records: git commit, number of automated tests passed, list of U-items checked, by whom and on which dataset, and the open (O) items still outstanding.

## 5. Sign-off

| Area | Criteria accepted | Date | Remarks |
|---|---|---|---|
| 1.1 Metadata | | | |
| 1.2 Targeted images | | | |
| 1.3 Segmentation | | | |
| 1.4 Patterns / co-localization | | | |
| 1.5 Registration | | | |
| 1.6 Online search | | | |
| 2b Several datasets (M1-M8) | | | Implemented; M7 needs the user's real datasets |
| 2 LLM agent (criteria L1-L11) | Approved by the user in chat ("go ahead with LLM agent implementation"); L10 pending the user's smoke test | 2026-12-10 | Tools: dropped registration, added safety limits (online queries off by default, no path arguments) |
