# Automated audit on your own data

`tools/audit_dataset.py` runs every headless feature on your imzML file(s) and checks the results against independent references, so problems with real data (large files, unusual m/z axes, odd coordinates) show up as a report instead of a crash.

```bash
conda activate msi-explorer
git pull
python tools/audit_dataset.py D:\data\sample1.imzML D:\data\sample2.imzML --out audit_reports
```

Options: `--thorough` also runs the slow segmentation methods (Ward, NMF) on datasets above 10,000 pixels; `--seed N`; `--baseline earlier.json` compares timings and statuses with an earlier run (use it after an update).

## What it checks

* **Load:** time, MB/s, spectra, dtype, shared axis, sorted m/z, empty spectra, duplicate or out-of-range coordinates, pixel fill.
* **Against the pyimzml parser:** 25 random spectra identical; an ion image equals a naive window sum on 200 random pixels; the mean spectrum conserves total intensity.
* **Features:** top peaks, targeted extraction (consistency with the single-ion tool), every normalization (TIC, RMS, median, peak) and noise reduction + TIC + hotspot removal (no NaN/inf/negative, TIC property, documented order), segmentation (three methods, same seed gives the same result), k scan, spatial patterns (deterministic, class distribution), co-localization.
* **Agent tools:** results are summaries (no array data, under 20 kB), file names do not leak, online queries are refused unless allowed.
* **Performance:** time and memory of every step.

Nothing is sent anywhere; online databases are never contacted.

## The report

`audit_<date>.md` (findings first, then every step) and `audit_<date>.json`. It contains counts, timings, settings and the m/z values of the strongest peaks, but no file names or paths. Read it before sharing; to share it, paste the `.md` into the chat.

Exit code 1 means at least one FAIL.
