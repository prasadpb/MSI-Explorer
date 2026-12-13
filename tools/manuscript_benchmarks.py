"""Compile the performance and software-verification evidence for a manuscript.

What it measures (all with a fixed seed, repeats and the spread reported):

1. environment: hardware, OS, Python and package versions, git commit;
2. scaling: every step of tools/benchmark_performance.py on synthetic datasets
   of increasing size (each size in its own process, so peak memory is clean),
   with the log-log scaling exponent per step;
3. baseline: ion images and targeted images against a plain per-spectrum
   reference (pyimzML parser + numpy), with speed-up and the maximum absolute
   difference (the results must be identical, not just fast);
4. test suite: pass/fail per test module (optional, ``--tests``);
5. optionally a real file (``--imzml``): same steps, the file name is not
   recorded.

Outputs in ``<out>/<timestamp>/``: ``results.json``, ``scaling.csv``,
``baseline.csv``, ``tests.csv``, ``scaling.png`` and ``performance_summary.md``
(Methods-style text and tables). Synthetic timings describe the software on
this machine, not any tissue; say so when you cite them.

Usage:
    python tools/manuscript_benchmarks.py --out manuscript_benchmarks \
        [--sizes 2000,5000,10000,20000] [--points 1500] [--repeats 5] \
        [--tests] [--imzml path/to/real.imzML]
"""
import argparse
import csv
import datetime
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))


# ------------------------------------------------------------ environment --
def environment():
    import numba
    import scipy
    import msi_spa
    import psutil

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT,
                                           text=True).strip()
        except Exception:
            return "unknown"

    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "msi_spa": msi_spa.__version__,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "numba": numba.__version__, "numba_threads": numba.get_num_threads(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu, "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "date": datetime.datetime.now().strftime("%Y-%m-%d"),
    }


# ---------------------------------------------------------------- scaling --
def run_size(n, points, repeats, out_dir, imzml=None):
    """One benchmark_performance.py run in its own process; returns its
    JSON (steps with median/min/max, peak RSS)."""
    cmd = [sys.executable, os.path.join(ROOT, "tools",
           "benchmark_performance.py"), "--points", str(points),
           "--repeats", str(repeats), "--out", out_dir]
    cmd += ["--imzml", imzml] if imzml else ["--spectra", str(n)]
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    before = set(glob.glob(os.path.join(out_dir, "perf_*.json")))
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    new = sorted(set(glob.glob(os.path.join(out_dir, "perf_*.json")))
                 - before)[-1]
    with open(new, encoding="utf-8") as f:
        return json.load(f)


def exponent(ns, ts):
    """Slope of log(time) against log(N); ~1 means linear scaling."""
    ok = [(n, t) for n, t in zip(ns, ts) if t and t > 0]
    if len(ok) < 3:
        return None
    x, y = np.log([o[0] for o in ok]), np.log([o[1] for o in ok])
    return float(np.polyfit(x, y, 1)[0])


# --------------------------------------------------------------- baseline --
def baseline(n, points, repeats, tmp_dir):
    """Per-spectrum reference vs the implementation on one synthetic file."""
    from pyimzml.ImzMLParser import ImzMLParser
    import benchmark_performance as bp
    from msi_spa._maldi_ms_data import Maldi_MS
    from msi_spa._targeted import batch_ion_images
    import warnings

    path = os.path.join(tmp_dir, "base.imzML")
    bp.make_dataset(path, n, points, "processed", "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = Maldi_MS(path)
    spectra = ms.get_all_spectra()
    targets = np.linspace(150, 950, 50)
    tol = 0.02
    rows = []

    def med(fn):
        ts = []
        out = None
        for _ in range(repeats):
            t = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts), out

    # reference: parse every spectrum, window-sum with numpy
    parser = ImzMLParser(path)
    coords = parser.coordinates

    def ref_images():
        ny = max(c[1] for c in coords)
        nx = max(c[0] for c in coords)
        imgs = np.zeros((len(targets), ny, nx))
        for i, (x, y, _) in enumerate(coords):
            mz, it = parser.getspectrum(i)
            mz = np.asarray(mz)
            it = np.asarray(it, dtype=np.float64)
            lo = np.searchsorted(mz, targets - tol, "left")
            hi = np.searchsorted(mz, targets + tol, "right")
            cs = np.concatenate([[0.0], np.cumsum(it)])
            imgs[:, y - 1, x - 1] = cs[hi] - cs[lo]
        return imgs

    t_ref, ref = med(ref_images)
    t_new, new = med(lambda: batch_ion_images(
        spectra, ms.coordinates, targets, tol))
    new = np.asarray(new.images if hasattr(new, "images") else new)
    diff = float(np.max(np.abs(new.reshape(ref.shape) - ref))) \
        if new.size == ref.size else float("nan")
    scale = float(np.max(np.abs(ref))) or 1.0
    rows.append({"operation": f"{len(targets)} ion images, {n} spectra",
                 "reference_s": round(t_ref, 3),
                 "msi_spa_s": round(t_new, 3),
                 "speed_up": round(t_ref / t_new, 1) if t_new else None,
                 "max_abs_diff": diff,
                 "max_rel_diff": diff / scale})
    return rows


# ------------------------------------------------------------------ tests --
def run_tests():
    """pytest per module (a full run can abort from a Qt crash); counts only."""
    rows = []
    files = sorted(glob.glob(os.path.join(ROOT, "src", "msi_spa", "_tests",
                                          "test_*.py")))
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"),
               QT_QPA_PLATFORM=os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    for f in files:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p",
                            "no:cacheprovider", f], capture_output=True,
                           text=True, env=env, timeout=1800)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        passed = sum(int(w) for w in _counts(last, "passed"))
        failed = sum(int(w) for w in _counts(last, "failed"))
        err = sum(int(w) for w in _counts(last, "error"))
        if not (passed or failed or err):  # progress line only (-q dots)
            passed = last.count(".")
            failed = last.count("F")
        rows.append({"module": os.path.basename(f), "passed": passed,
                     "failed": failed, "errors": err,
                     "returncode": r.returncode})
    return rows


def _counts(line, word):
    import re
    return re.findall(r"(\d+) " + word, line)


# ----------------------------------------------------------------- output --
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure(path, sizes, scaling, steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for st in steps:
        ts = [scaling[n]["steps"][st]["median_s"] for n in sizes]
        lo = [scaling[n]["steps"][st]["min_s"] for n in sizes]
        hi = [scaling[n]["steps"][st]["max_s"] for n in sizes]
        ax[0].errorbar(sizes, ts, yerr=[np.subtract(ts, lo),
                                        np.subtract(hi, ts)],
                       marker="o", capsize=2, label=st)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("spectra"); ax[0].set_ylabel("time (s), median, min-max")
    ax[0].legend(fontsize=7); ax[0].set_title("Run time")
    ax[1].plot(sizes, [scaling[n]["peak_rss_mb"] for n in sizes], "o-")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("spectra"); ax[1].set_ylabel("peak memory (MB)")
    ax[1].set_title("Peak resident memory")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def summary_md(env, args, sizes, scaling, expo, base, tests, real):
    L = ["# Performance and verification summary", "",
         "Generated by `tools/manuscript_benchmarks.py`. Synthetic data "
         "describe the software on this machine, not tissue.", "",
         "## Environment", ""]
    L += [f"- {k}: {v}" for k, v in env.items()]
    L += ["", "## Methods text (edit before use)", "",
          f"Run times were measured on a {env['cpu']} ({env['logical_cores']} "
          f"logical cores, {env['ram_gb']} GB RAM) under {env['os']} with "
          f"Python {env['python']}, NumPy {env['numpy']}, SciPy "
          f"{env['scipy']} and Numba {env['numba']} (MSI-Spa "
          f"{env['msi_spa']}, commit {env['git_commit']}). Synthetic "
          f"imzML files in processed mode (float32, about {args.points} "
          f"peaks per spectrum, fixed random seed) with "
          f"{', '.join(str(s) for s in sizes)} spectra were generated; each "
          f"size was run in a separate process to isolate peak memory. Every "
          f"step was repeated {args.repeats} times and the median with the "
          "minimum-maximum range is reported. Scaling exponents are the "
          "slope of log run time against log number of spectra (1 = linear).",
          "", "## Scaling (median seconds; min-max in the CSV/JSON)", ""]
    steps = list(scaling[sizes[0]]["steps"])
    L.append("| step | " + " | ".join(f"{n}" for n in sizes)
             + " | exponent |")
    L.append("|---|" + "---|" * (len(sizes) + 1))
    for st in steps:
        cells = [f"{scaling[n]['steps'][st]['median_s']}" for n in sizes]
        e = expo.get(st)
        L.append(f"| {st} | " + " | ".join(cells)
                 + f" | {e:.2f} |" if e is not None else
                 f"| {st} | " + " | ".join(cells) + " | n/a |")
    L.append("| peak memory (MB) | " + " | ".join(
        f"{scaling[n]['peak_rss_mb']:.0f}" for n in sizes) + " | |")
    if base:
        L += ["", "## Against a per-spectrum reference (identical results "
              "required)", "",
              "| operation | reference s | MSI-Spa s | speed-up | max abs "
              "diff | max rel diff |", "|---|---|---|---|---|---|"]
        for r in base:
            L.append(f"| {r['operation']} | {r['reference_s']} | "
                     f"{r['msi_spa_s']} | {r['speed_up']}x | "
                     f"{r['max_abs_diff']:.3g} | {r['max_rel_diff']:.3g} |")
    if tests:
        tp = sum(t["passed"] for t in tests)
        tf = sum(t["failed"] + t["errors"] for t in tests)
        L += ["", "## Test suite", "",
              f"{tp} tests passed, {tf} failed or errored in "
              f"{len(tests)} modules (see tests.csv). Modules that cannot "
              "run headless (Qt) are listed with their return code."]
    if real:
        L += ["", "## Real dataset (file name not recorded)", "",
              "| step | median s | min | max |", "|---|---|---|---|"]
        for st, v in real["steps"].items():
            L.append(f"| {st} | {v['median_s']} | {v['min_s']} | "
                     f"{v['max_s']} |")
        L.append(f"\nPeak memory {real['peak_rss_mb']:.0f} MB; "
                 f"{real['dataset']}.")
    L += ["", "## Not covered here", "",
          "Accuracy on real tissue (mass accuracy, annotation, spatial "
          "classes, segmentation against histology) is not a timing result; "
          "see docs/verification_status.md and the benchmark tools. "
          "Timings on a shared or loaded computer can vary several-fold; "
          "use the spread, not a single value."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="manuscript_benchmarks")
    ap.add_argument("--sizes", default="2000,5000,10000,20000")
    ap.add_argument("--points", type=int, default=1500)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--baseline-spectra", type=int, default=3000)
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--imzml", default=None)
    a = ap.parse_args(argv)
    sizes = [int(s) for s in a.sizes.split(",")]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(a.out, stamp)
    os.makedirs(out, exist_ok=True)
    raw = os.path.join(out, "raw")

    env = environment()
    print("environment:", env, flush=True)
    scaling = {}
    for n in sizes:
        print(f"scaling: {n} spectra ...", flush=True)
        scaling[n] = run_size(n, a.points, a.repeats, raw)
    steps = list(scaling[sizes[0]]["steps"])
    expo = {st: exponent(sizes, [scaling[n]["steps"][st]["median_s"]
                                 for n in sizes]) for st in steps}

    import tempfile
    print("baseline comparison ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="msi_base_") as tmp:
        base = baseline(a.baseline_spectra, a.points, min(a.repeats, 3), tmp)
    tests = run_tests() if a.tests else []
    real = run_size(0, 0, a.repeats, raw, imzml=a.imzml) if a.imzml else None

    write_csv(os.path.join(out, "scaling.csv"), [
        {"spectra": n, "step": st, **scaling[n]["steps"][st],
         "peak_rss_mb": scaling[n]["peak_rss_mb"]}
        for n in sizes for st in steps])
    write_csv(os.path.join(out, "baseline.csv"), base)
    write_csv(os.path.join(out, "tests.csv"), tests)
    key = [s for s in steps if s in ("load", "mean spectrum",
           "bin_spectra (0.1 Da)", "noise reduction", "hotspot removal")
           or "targeted" in s]
    figure(os.path.join(out, "scaling.png"), sizes, scaling, key)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": env, "args": {k: v for k, v in
                   vars(a).items() if k != "imzml"}, "scaling": scaling,
                   "exponents": expo, "baseline": base, "tests": tests,
                   "real": real}, f, indent=1, default=str)
    with open(os.path.join(out, "performance_summary.md"), "w",
              encoding="utf-8") as f:
        f.write(summary_md(env, a, sizes, scaling, expo, base, tests, real))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
