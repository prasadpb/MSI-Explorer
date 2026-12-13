"""Timing benchmark for loading and processing large imzML datasets.

Generates a synthetic dataset (nothing is read from or written to the repo)
and times the main operations through the public APIs, so the same script
measures the code before and after an optimisation.

Usage:
    python tools/benchmark_performance.py --spectra 4000 --points 3000 \
        --mode processed --dtype float32 [--dir /path/for/temp/files]
"""
import argparse
import os
import shutil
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=int, default=2000)
    ap.add_argument("--points", type=int, default=3000)
    ap.add_argument("--mode", choices=["processed", "continuous"],
                    default="processed")
    ap.add_argument("--dtype", choices=["float32", "float64"],
                    default="float32")
    ap.add_argument("--dir", default=None, help="folder for temp files")
    ap.add_argument("--targets", type=int, default=50)
    a = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="msi_bench_", dir=a.dir)
    try:
        path = os.path.join(tmp, "bench.imzML")
        t = time.perf_counter()
        make_dataset(path, a.spectra, a.points, a.mode, a.dtype)
        ibd = os.path.getsize(path[:-5] + "ibd") / 1e6
        print(f"dataset: {a.spectra} spectra x ~{a.points} points, "
              f"{a.mode}, {a.dtype}, .ibd {ibd:.0f} MB "
              f"(generated in {time.perf_counter() - t:.0f} s)")
        rows = []
        from msi_explorer._maldi_ms_data import Maldi_MS
        from msi_explorer._mean_spectrum import mean_spectrum
        from msi_explorer._segmentation import bin_spectra, make_bins
        from msi_explorer._targeted import batch_ion_images

        ms = timed("load", lambda: Maldi_MS(path), rows)
        spectra = ms.get_all_spectra()
        timed("1 ion image (raw)", lambda: ms.get_ion_image(500.0, 0.05), rows)
        targets = np.linspace(150, 950, a.targets)
        timed(f"{a.targets} targeted images",
              lambda: batch_ion_images(spectra, ms.coordinates, targets,
                                       0.02), rows)
        timed("mean spectrum", lambda: mean_spectrum(spectra), rows)
        edges = make_bins(100.0, 1000.0, 0.1)
        timed("bin_spectra (0.1 Da)", lambda: bin_spectra(spectra, edges),
              rows)
        timed("percentile (noise limit)", lambda: ms.get_percentile(1.0),
              rows)
        timed("normalize tic", lambda: ms.normalize("tic"), rows)
        timed("1 ion image (normalized)",
              lambda: ms.get_ion_image(500.0, 0.05), rows)
        timed("noise reduction", lambda: ms.noise_reduction(0.01), rows)
        timed("hotspot removal", lambda: ms.remove_hotspots(99.0), rows)
        return rows
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
