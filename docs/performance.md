# Performance notes

## What changed (2.0.0a1)

Spectra are held in one flat, typed store (`PeakStore`, `_peakstore.py`) instead of a Python list of arrays, and the operations that dominate run time on large files use compiled, multi-threaded kernels:

* ion images, targeted images, binning for segmentation and the mean/ROI mean spectrum work on the whole dataset at once;
* the raw ion image no longer re-reads the `.ibd` file on every call;
* normalization, noise reduction and hotspot removal no longer loop over spectra in Python and keep the data in its stored type (float32 stays float32; sums use float64);
* loading reads the `.ibd` file in one sequential pass; the window stays responsive (button shows "Loading ...") while it loads or centroids;
* `lxml` is now a dependency (much faster imzML XML parsing than the standard library fallback).

Pre-processing now always starts from the acquired data: pressing **Execute** again does not stack noise reduction on earlier results, and the ion image shown after noise reduction/hotspot removal reflects the processed spectra (before, an ion image of non-normalized data was always read back from the file). Centroiding replaces the acquired data; run **Execute** afterwards.

## Benchmark (synthetic data, sandbox, warm file cache, 16 GB RAM)

`python tools/benchmark_performance.py --spectra 20000 --points 4000 --mode processed --dtype float32` (480 MB `.ibd`):

| Step | Before | After |
|---|---|---|
| mean spectrum of all pixels | 48.0 s | 2.1 s |
| binning for segmentation (0.1 Da) | 7.9 s | 2.5 s |
| 50 targeted images | 0.68 s | 0.06 s |
| 1 ion image, raw data | 0.28 s | 0.17 s (no file re-read) |
| normalize (TIC) | 0.32 s | 0.13 s |
| noise reduction | 1.1 s | 0.9 s |
| hotspot removal | 0.8 s | 0.6 s |
| peak memory (RSS) | 4.1 GB | 1.8 GB |
| load (XML parse + binary read) | 2.1 s | 2.5 s |

Loading did not get faster in this test: about half is parsing the imzML XML and the rest is reading the file. For files of several GB, disk speed and XML size dominate; the gains are in everything done after loading. Numbers from your own data will differ.

## Tips

* Keep the `.imzML/.ibd` on a local SSD (copy from network shares first).
* RAM needed is about the size of the `.ibd` file plus one copy while pre-processing (more for profile data that is centroided).
* The first call of each compiled function in a session takes a moment (compilation, cached afterwards).
* Segmentation features are binned and sparse; a larger bin width (e.g. 0.2-0.5 Da) lowers memory use on very large datasets.
* Crop or use an ROI mean spectrum if only a region matters.

## Limits

Datasets larger than RAM are not supported by the in-memory store. Intensities stored as float32 are processed as float32 (results can differ from float64 in the last digits; equality tests use a relative tolerance of 1e-6).

## 2026-12-13 session: tool fix, real-data baseline, mean_spectrum pass-1 fix

**The benchmark tool itself was broken on Windows.** `tools/benchmark_performance.py` hard-imported the Unix-only `resource` module and crashed on import here, so none of this machine's numbers above this section had ever been measured before -- that's almost certainly why `HANDOFF.md`'s "peak memory" open-work item was never done. Switched `rss_mb()` to `psutil` (already an indirect dependency via napari; now declared directly in `setup.cfg`'s `testing` extra). Also added `--repeats` and `--out`, because timings on this machine vary run to run by up to ~5x on identical code and data (see below) -- a single sample is not trustworthy; the tool now reports median/min/max over N repeats and writes `perf_<stamp>.json`/`.md` into `--out`.

**Measurement noise on this machine is large.** Three repeats of the identical 4000-spectra benchmark gave `bin_spectra`: 2.81 s, 13.97 s, 2.57 s -- a ~5x outlier with nothing else changed. Treat any single before/after timing claim (including the "Before/After" table above, from a different, presumably quieter machine) with that in mind; prefer median-of-several-repeats and same-process comparisons over one-shot wall-clock numbers.

**Real dataset baseline** (kidney imzML, 44048 spectra, ~2.8 GB imzML+ibd; numbers only, no raw data): load ~25-45 s, peak RSS during load->TIC-normalize->noise-reduce->hotspot pipeline ~4.9-5.0 GB, i.e. **~1.75x the file size**, not the ~2.5x this doc's open-work note had assumed -- revise down pending a reproduction at a different scale or dtype. The RSS/file-size ratio is not constant: it falls from ~20x at a 18 MB synthetic file to ~3.6x at 359 MB to ~1.75x at 2.8 GB, because a roughly fixed ~300 MB Python/numpy/Qt/napari import floor dominates small files and becomes negligible for large ones.

**`mean_spectrum`'s pass-1 (key-range) loop was a real bottleneck, but not the dominant one.** Profiling (`cProfile`) showed `_peakstore.py`'s `mean_spectrum` spending most of its own time in a pure-Python `for i in idx:` loop that called `.min()`/`.max()` once per spectrum before binning -- it only runs when spectra don't share one m/z axis, which is the real kidney dataset's case (per-spectrum peak counts range 612-14739). Fixed: when `store.is_sorted` (an existing, cached invariant the class already relies on elsewhere, e.g. `bin_spectra` requires it) the per-spectrum range is just each spectrum's first and last m/z element, read with one vectorised fancy-index, no loop; when not sorted, a new compiled (`numba`) full-scan fallback (`_spectrum_mz_range`) keeps correctness without assuming order. Added `test_mean_spectrum_unsorted_key_range_fallback` to exercise that fallback against the reference implementation (the existing unsorted test only covered `bin_spectra`'s fallback, not this one).

Trade-offs considered for this fix:
- **Rejected: assume sortedness without checking** (use `mz[0]`/`mz[-1]` unconditionally). Faster still, but `mean_spectrum` never required `is_sorted` before, so this would silently return a wrong range on the one input shape (unsorted m/z within a spectrum) the class is explicitly built to tolerate elsewhere -- not acceptable under this project's no-silent-wrong-results rule.
- **Rejected: `np.minimum.reduceat`/`np.maximum.reduceat` over the full `store.mz` array.** Avoids `numba` entirely, but `reduceat`'s segment semantics break silently for a non-contiguous ROI selection (`indices` not covering every spectrum in order) and for zero-length spectra (a zero-length segment's "reduce" degenerates to reading one element of the *next* segment) -- fixable, but fragile enough that a correctness bug could pass casual testing. Chosen fix instead reuses the file's existing `numba` fallback pattern (`_check_sorted`, `_nonzero_stats` already do the same thing), which handles zero-length spectra and ROI subsets by construction.
- **Cost of the `is_sorted` check itself.** It's a cached *instance* attribute, not a global cache: a brand-new `PeakStore`/`Maldi_MS` object pays the full compiled scan once (measured ~1.0-1.2 s on the real dataset) the first time anything queries it. If `mean_spectrum` is the first caller in a session, this fix's "free" fast path isn't actually free the first time -- it's ~1 s, paid once per loaded dataset, and reused (including by `bin_spectra`) for the rest of that session.
- **Net effect is modest, not the large win a smaller-scale profile suggested.** `mean_spectrum`'s pass-1 loop itself dropped from ~1.0-1.9 s to ~0.005-0.008 s in isolation (measured in-process, same loaded data, same `is_sorted` warm state) -- but pass-1 was only ever a fraction of the real dataset's full `mean_spectrum` cost. Pass-2 (concatenating peaks across all 44048 spectra and `np.bincount`-ing them onto a 3,053,834-entry merged m/z axis) dominates and is untouched by this fix. Same-process, same-data, old-vs-new full-function comparison (2 repeats each, `is_sorted` pre-warmed for both): old 23.1 s / 15.6 s, new 13.6 s / 14.5 s -- roughly a **10-40% reduction** in `mean_spectrum`'s total real-data time, with the new version's repeats also landing closer together (less variance), not the "half or more" guessed from the smaller synthetic profile before this was measured properly. Results verified bit-identical between old and new code on both synthetic (`test_peakstore.py`, 36 tests) and real data.
- **Remaining bottleneck (not fixed here):** pass-2's per-call cost of concatenating and rebinning hundreds of millions of peaks onto a multi-million-entry axis. A future win would come from caching the merged axis/sums across repeated calls with the same selection, or from a compiled single-pass accumulation instead of `concatenate` + `bincount` per chunk -- not attempted in this session since it changes the function's internal data flow more substantially and wasn't asked for.

Synthetic regression baselines (no real data, `--repeats 3`) are in `perf_reports/`: `perf_20261213_143933.*` (4000 spectra) and `perf_20261213_144055.*` (10000 spectra).

## 2026-12-17 session: mean_spectrum pass-2 fix (the real bottleneck)

The previous session's "remaining bottleneck" note above was right: pass-2, not pass-1, dominates real-data `mean_spectrum` cost. Fixed it.

**What pass-2 was doing.** For each chunk of selected spectra it built a Python list of array slices, `np.concatenate`-d them into one float64 m/z array and one float64 intensity array (copying and upcasting every peak twice), computed a separate `key = np.rint(mz * scale).astype(np.int64)` array (a third full-size array), then called `np.bincount(key, weights=inten, minlength=span)` and a fancy-index `seen[key] = True`. That's at minimum four full passes over every peak plus several large temporary allocations, repeated once per chunk (`chunk_peaks=4_000_000`).

**The fix.** A single compiled (`numba`, serial) kernel, `_merge_accumulate`, walks every peak of every selected spectrum directly in the flat `store.mz`/`store.inten` arrays -- no concatenation, no intermediate `key` array -- computing each peak's merged-axis key and accumulating `sums`/`seen` in the same loop iteration. This removes the chunking loop entirely (`chunk_peaks` parameter dropped: nothing left to bound, since no per-chunk buffer is ever materialized). Kept serial, not `prange`-parallel: different spectra's peaks can land on the same key, and numba has no atomic add for arbitrary CPU scatter writes, so parallelising across spectra would race on `sums`/`seen`. Verified bit-identical to the old implementation via `test_peakstore.py`/`test_mean_spectrum.py` (36 tests) and a same-process, same-loaded-data, old-vs-new comparison on the real dataset.

**Real-data result.** Same-process comparison (one real-dataset load, both versions run against the same in-memory `PeakStore`, 2 repeats each): old **34.2 s / 40.1 s**, new **3.8 s / 3.8 s** -- roughly a **9-10x reduction**, not the "10-40%" the pass-1-only fix achieved last session, because pass-2's full-dataset scatter-accumulate really was the dominant cost all along. Output identical (`np.array_equal`/`np.allclose` both true) between old and new on the real data. Full test suite green (exit 0) before and after.

Why this is larger than the earlier pass-1 fix even though both target the same function: pass-1 only ever cost ~1-2 s out of a ~15-40 s call; pass-2's repeated array copies and casts, multiplied across hundreds of millions of peaks and several chunks, were the real cost, and collapsing them into one compiled, allocation-free pass removes nearly all of it. The remaining ~3.8 s is close to the floor for this operation: one sequential read of every peak plus writing the ~3M-entry output axis.
