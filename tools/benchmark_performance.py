"""Timing benchmark for loading and processing large imzML datasets.

Generates a synthetic dataset (nothing is read from or written to the repo)
and times the main operations through the public APIs, so the same script
measures the code before and after an optimisation. Timings on a loaded
Windows machine vary run to run (observed up to ~2-3x on identical code and
data); use --repeats > 1 and read the spread, not a single sample.

Usage:
    python tools/benchmark_performance.py --spectra 4000 --points 3000 \
        --mode processed --dtype float32 --repeats 3 --out perf_reports \
        [--dir /path/for/temp/files]
"""
import argparse
import datetime
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

_peak_rss_bytes = 0


def rss_mb():
    """Peak resident memory seen so far, in MB (sampled at each call)."""
    global _peak_rss_bytes
    cur = psutil.Process().memory_info().rss
    _peak_rss_bytes = max(_peak_rss_bytes, cur)
    return _peak_rss_bytes / 1e6


def make_dataset(path, n, points, mode, dtype, seed=0, mz_lo=100.0,
                 mz_hi=1000.0):
    from pyimzml.ImzMLWriter import ImzMLWriter
    rng = np.random.default_rng(seed)
    nx = int(np.ceil(np.sqrt(n)))
    dt = np.dtype(dtype).type
    axis = np.linspace(mz_lo, mz_hi, points)
    with ImzMLWriter(path, mz_dtype=dt, intensity_dtype=dt, mode=mode,
                     spec_type="centroid") as w:
        for i in range(n):
            x, y = i % nx + 1, i // nx + 1
            if mode == "continuous":
                inten = np.zeros(points)
                k = rng.integers(points // 20, points // 5)
                idx = rng.choice(points, k, replace=False)
                inten[idx] = rng.gamma(2.0, 50.0, k)
                w.addSpectrum(axis, inten, (x, y, 1))
            else:
                k = int(rng.integers(points // 2, points))
                mz = np.sort(rng.uniform(mz_lo, mz_hi, k))
                w.addSpectrum(mz, rng.gamma(2.0, 50.0, k), (x, y, 1))
    return nx


def timed(label, fn, rows):
    t = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t
    rows.append((label, dt, rss_mb()))
    print(f"{label:<34s}{dt:9.2f} s   peak RSS {rss_mb():8.0f} MB", flush=True)
    return out


def run_once(path, a):
    """One pass through the operations on the dataset at ``path``; returns
    the ``timed()`` rows (label, seconds, peak_rss_mb so far)."""
    global _peak_rss_bytes
    _peak_rss_bytes = 0
    rows = []
    from msi_spa._maldi_ms_data import Maldi_MS
    from msi_spa._mean_spectrum import mean_spectrum
    from msi_spa._segmentation import bin_spectra, make_bins
    from msi_spa._targeted import batch_ion_images

    ms = timed("load", lambda: Maldi_MS(path), rows)
    spectra = ms.get_all_spectra()
    timed("1 ion image (raw)", lambda: ms.get_ion_image(500.0, 0.05), rows)
    targets = np.linspace(150, 950, a.targets)
    timed(f"{a.targets} targeted images",
          lambda: batch_ion_images(spectra, ms.coordinates, targets, 0.02),
          rows)
    timed("mean spectrum", lambda: mean_spectrum(spectra), rows)
    edges = make_bins(100.0, 1000.0, 0.1)
    timed("bin_spectra (0.1 Da)", lambda: bin_spectra(spectra, edges), rows)
    timed("percentile (noise limit)", lambda: ms.get_percentile(1.0), rows)
    timed("normalize tic", lambda: ms.normalize("tic"), rows)
    timed("1 ion image (normalized)",
          lambda: ms.get_ion_image(500.0, 0.05), rows)
    timed("noise reduction", lambda: ms.noise_reduction(0.01), rows)
    timed("hotspot removal", lambda: ms.remove_hotspots(99.0), rows)
    return rows


def write_report(out_dir, stamp, args_used, dataset_info, runs):
    """``runs`` is a list (one per repeat) of rows from ``run_once``.
    Writes ``perf_<stamp>.json`` (raw) and ``perf_<stamp>.md`` (median,
    min, max per step) into ``out_dir``; returns both paths."""
    os.makedirs(out_dir, exist_ok=True)
    labels = [label for label, _, _ in runs[0]]
    by_label = {label: [r[i][1] for r in runs]
               for i, label in enumerate(labels)}
    peak_rss = max(r[-1][2] for r in runs)
    stats = {label: {"median_s": round(statistics.median(secs), 3),
                     "min_s": round(min(secs), 3),
                     "max_s": round(max(secs), 3)}
             for label, secs in by_label.items()}

    jpath = os.path.join(out_dir, f"perf_{stamp}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp, "args": args_used, "dataset": dataset_info,
                   "repeats": len(runs), "peak_rss_mb": round(peak_rss, 0),
                   "steps": stats}, f, indent=1)

    mpath = os.path.join(out_dir, f"perf_{stamp}.md")
    lines = [f"# Performance benchmark {stamp}", "",
            f"Dataset: {dataset_info}", "",
            f"Repeats: {len(runs)}. Peak RSS observed: {peak_rss:.0f} MB.", "",
            "| step | median s | min s | max s |", "|---|---|---|---|"]
    for label in labels:
        s = stats[label]
        lines.append(f"| {label} | {s['median_s']} | {s['min_s']} | "
                     f"{s['max_s']} |")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return jpath, mpath


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra", type=int, default=2000)
    ap.add_argument("--points", type=int, default=3000)
    ap.add_argument("--mode", choices=["processed", "continuous"],
                    default="processed")
    ap.add_argument("--dtype", choices=["float32", "float64"],
                    default="float32")
    ap.add_argument("--dir", default=None, help="folder for temp files")
    ap.add_argument("--imzml", default=None,
                    help="benchmark this existing imzML file instead of a "
                         "synthetic one (the file name is not recorded)")
    ap.add_argument("--targets", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1,
                    help="repeat the timed operations this many times and "
                         "report median/min/max (timings vary run to run)")
    ap.add_argument("--out", default=None,
                    help="write perf_<stamp>.json/.md here; default: print "
                         "only")
    a = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="msi_bench_", dir=a.dir)
    try:
        t = time.perf_counter()
        if a.imzml:
            path = a.imzml
            base = os.path.splitext(path)[0]
            ibd_path = base + ".ibd"
            if not os.path.exists(ibd_path):
                ibd_path = base + ".IBD"
            ibd = os.path.getsize(ibd_path) / 1e6
            dataset_info = f"real dataset, .ibd {ibd:.0f} MB"
        else:
            path = os.path.join(tmp, "bench.imzML")
            make_dataset(path, a.spectra, a.points, a.mode, a.dtype)
            ibd = os.path.getsize(path[:-5] + "ibd") / 1e6
            dataset_info = (f"Synthetic dataset only (not real data): "
                            f"{a.spectra} spectra x ~{a.points} points, "
                            f"{a.mode}, {a.dtype}, .ibd {ibd:.0f} MB")
        print(f"dataset: {dataset_info} "
              f"(generated in {time.perf_counter() - t:.0f} s)")
        runs = []
        for r in range(a.repeats):
            if a.repeats > 1:
                print(f"\n-- repeat {r + 1}/{a.repeats} --")
            runs.append(run_once(path, a))
        if a.out:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            jpath, mpath = write_report(a.out, stamp,
                                        {k: v for k, v in vars(a).items()
                                         if k not in ("imzml", "dir")},
                                        dataset_info,
                                        runs)
            print(f"\nreport: {mpath}")
        return runs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
