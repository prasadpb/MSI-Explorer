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
