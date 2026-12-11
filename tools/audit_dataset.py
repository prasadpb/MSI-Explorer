"""Automated audit of MSI-Explorer on YOUR imzML file(s).

Runs every headless feature (load, metadata, ion images, mean spectrum,
top peaks, targeted extraction, all pre-processing options, segmentation,
k scan, spatial patterns, co-localization, agent-tool determinism and
privacy) and checks results against independent references. Every step is
timed, memory is recorded, exceptions are caught and reported, nothing
aborts the run.

    python tools/audit_dataset.py path/to/data.imzML [more.imzML ...]
        [--out DIR] [--seed 0] [--thorough] [--baseline earlier.json]

Writes ``audit_<n>.md`` (human-readable) and ``audit_<n>.json`` into --out
(default: current folder). The report contains NO raw data, NO file names or
paths (files are numbered), but it does list m/z values of the strongest
peaks and counts; read it before sharing it. Online databases are never
contacted. ``--thorough`` also runs the slow segmentation methods (Ward,
NMF) on large datasets. ``--baseline`` compares timings with an earlier
JSON report (after you ``git pull`` an update).
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

PASS, INFO, WARN, FAIL = "PASS", "INFO", "WARN", "FAIL"


def rss_mb():
    return psutil.Process().memory_info().rss / 2 ** 20 if psutil else None


def peak_mb():
    if psutil:
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)          # Windows
        if peak:
            return peak / 2 ** 20
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        return rss_mb()


class Report:
    def __init__(self):
        self.steps = []
        self.meta = {}

    def add(self, name, status, seconds=None, details=None, rss=None):
        rec = {"step": name, "status": status,
               "seconds": None if seconds is None else round(seconds, 3),
               "rss_mb": None if rss is None else round(rss),
               "details": details or []}
        self.steps.append(rec)
        sec = "" if seconds is None else f" {seconds:7.2f}s"
        print(f"[{status:4}]{sec}  {name}", flush=True)
        for d in rec["details"]:
            print(f"         {d}", flush=True)
        return rec


class Step:
    """Context manager: times a block, collects notes, catches errors.

    Inside the block call ``s.check(cond, msg)`` (FAIL if not cond),
    ``s.warn(msg)`` and ``s.note(msg)``.
    """

    def __init__(self, rep, name):
        self.rep, self.name = rep, name
        self.notes, self.status = [], PASS

    def note(self, msg):
        self.notes.append(str(msg))

    def warn(self, msg):
        self.notes.append("WARN: " + str(msg))
        if self.status == PASS:
            self.status = WARN

    def check(self, cond, msg):
        if not cond:
            self.notes.append("FAIL: " + str(msg))
            self.status = FAIL
        return bool(cond)

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, et, ev, tb):
        dt = time.perf_counter() - self.t0
        if ev is not None:
            self.status = FAIL
            last = traceback.format_exception_only(et, ev)[-1].strip()
            where = traceback.extract_tb(tb)[-1]
            self.notes.append(f"EXCEPTION {last} at "
                              f"{os.path.basename(where.filename)}:"
                              f"{where.lineno}")
            self.notes.extend("  " + ln for ln in "".join(
                traceback.format_tb(tb)[-4:]).splitlines() if ln.strip())
        self.rep.add(self.name, self.status, dt, self.notes, rss_mb())
        return True                                    # never abort the run


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str)
                          .encode()).hexdigest()[:12]


# ----------------------------------------------------------------------
def audit(path, idx, args, rep):
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer.llm.privacy import contains_array_like
    from msi_explorer.llm.session import AnalysisSession
    from msi_explorer.llm.tools import run_tool

    tag = f"file{idx}"
    rnd = random.Random(args.seed)
    ctx = {}

    ibd = os.path.splitext(path)[0] + ".ibd"
    size_mb = os.path.getsize(ibd) / 2 ** 20 if os.path.exists(ibd) else None
    rep.meta[tag] = {"imzML_mb": round(os.path.getsize(path) / 2 ** 20, 1),
                     "ibd_mb": None if size_mb is None else round(size_mb, 1)}

    # -- load ------------------------------------------------------------
    with Step(rep, f"{tag}: load") as s:
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ms = Maldi_MS(path)
        ctx["ms"] = ms
        dt = time.perf_counter() - t
        n = len(ms.spectra)
        st = ms.spectra
        s.note(f"{n} spectra, {st.inten.dtype} intensities, "
               f"{st.mz.dtype} m/z, shared axis={st.shared_axis}, "
               f"sorted={st.is_sorted}, {st.nbytes / 2 ** 20:.0f} MB in "
               "memory")
        if size_mb:
            s.note(f"throughput {size_mb / max(dt, 1e-9):.0f} MB/s "
                   "(.ibd)")
            if dt > 30 and size_mb / dt < 40:
                s.warn("slow load (< 40 MB/s); check the disk (network "
                       "drive? antivirus?)")
        s.check(n > 0, "no spectra")
        s.check(st.is_sorted, "m/z not sorted within spectra: the fast "
                              "paths fall back to slow loops")
        lens = st.length
        n_empty = int((lens == 0).sum())
        if n_empty:
            s.warn(f"{n_empty} spectra are empty")
        coords = np.asarray(ms.coordinates)
        imz = ms.p.imzmldict
        shape = (int(imz["max count of pixels y"]),
                 int(imz["max count of pixels x"]))
        ctx["shape"] = shape
        uniq = len({(int(a), int(b), int(c)) for a, b, c in coords})
        s.note(f"image {shape[1]} x {shape[0]} px, {uniq}/{n} unique "
               f"coordinates, fill {n / (shape[0] * shape[1]):.0%}")
        s.check(uniq == n, f"{n - uniq} duplicate coordinates (pixels "
                           "overwrite each other in images)")
        s.check(coords[:, 0].max() <= shape[1] and
                coords[:, 1].max() <= shape[0],
                "coordinates exceed the declared image size")
        s.note(f"centroid-mode detection: {ms.check_centroid()}")
        rep.meta[tag].update(n_spectra=n, shape=list(shape),
                             dtype=str(st.inten.dtype),
                             shared_axis=bool(st.shared_axis),
                             load_s=round(dt, 2))
    if "ms" not in ctx:
        return
    ms = ctx["ms"]
    n = len(ms.spectra)

    # -- independent reference: pyimzml -------------------------------------
    with Step(rep, f"{tag}: spectra equal the pyimzml parser") as s:
        picks = rnd.sample(range(n), min(25, n))
        bad = 0
        for i in picks:
            mz_ref, in_ref = ms.p.getspectrum(i)
            mz, inten = ms.spectra[i]
            if not (np.array_equal(np.asarray(mz_ref, dtype=mz.dtype), mz)
                    and np.array_equal(np.asarray(in_ref,
                                                  dtype=inten.dtype),
                                       inten)):
                bad += 1
        s.check(bad == 0, f"{bad}/{len(picks)} sampled spectra differ from "
                          "the parser")
        s.note(f"{len(picks)} random spectra compared")

    # -- session / tools ------------------------------------------------------
    def new_session():
        return AnalysisSession(ms)

    sess = new_session()
    outs = {}

    def tool(step, name, **kw):
        out = run_tool(sess, name, kw)
        outs[name] = out
        step.check(not out.error, f"{name} returned an error: "
                                  f"{str(out.result)[:200]}")
        step.check(not contains_array_like(out.result),
                   f"{name} result contains array-like data (privacy)")
        size = len(json.dumps(out.result, default=str))
        step.check(size < 20500, f"{name} result is {size} bytes (> 20 kB "
                                 "cap)")
        return out

    with Step(rep, f"{tag}: dataset_summary / processing_state") as s:
        out = tool(s, "dataset_summary")
        tool(s, "processing_state")
        blob = json.dumps(out.result, default=str).lower()
        s.check(os.path.basename(path).lower() not in blob,
                "file name leaked into the summary (privacy)")

    top = []
    with Step(rep, f"{tag}: top_peaks (mean spectrum)") as s:
        out = tool(s, "top_peaks", n=50)
        top = out.result.get("peaks", [])
        s.note(f"{len(top)} peaks; strongest m/z "
               f"{[round(p['mz'], 4) for p in top[:5]]}")
        lo, hi = sess.mz_range
        s.check(all(lo <= p["mz"] <= hi for p in top),
                "a peak lies outside the acquired m/z range")
        s.check(all(0 <= p["coverage"] <= 1 for p in top),
                "coverage outside 0-1")
        s.check(len(top) >= 5, "fewer than 5 peaks found")
        mean_total = float(sum(p["mean_intensity"] for p in top))
        s.note(f"top-{len(top)} peaks sum to mean intensity "
               f"{mean_total:.4g}")
    mzs = [p["mz"] for p in top]

    # raw ion image vs naive reference
    with Step(rep, f"{tag}: ion image vs naive reference") as s:
        mz0 = mzs[0]
        img = ms.get_ion_image(mz0, mz0 * 5e-6)
        s.check(np.isfinite(img).all() and (img >= 0).all(),
                "ion image has NaN/inf/negative values")
        s.check(img.shape == ctx["shape"], f"image shape {img.shape} != "
                f"{ctx['shape']}")
        tol = mz0 * 5e-6
        coords = ms.coordinates
        err = 0
        for i in rnd.sample(range(n), min(200, n)):
            mz, inten = ms.p.getspectrum(i)
            mz = np.asarray(mz)
            ref = float(np.asarray(inten, dtype=np.float64)[
                (mz >= mz0 - tol) & (mz <= mz0 + tol)].sum())
            x, y = coords[i][0], coords[i][1]
            if not np.isclose(img[y - 1, x - 1], ref, rtol=1e-4,
                              atol=1e-6 * max(abs(ref), 1.0)):
                err += 1
        s.check(err == 0, f"{err}/200 sampled pixels differ from a naive "
                          "window sum")
        t = time.perf_counter()
        ms.get_ion_image(mz0, tol)
        s.note(f"one ion image: {time.perf_counter() - t:.3f} s")

    with Step(rep, f"{tag}: mean spectrum conserves total intensity") as s:
        from msi_explorer._mean_spectrum import mean_spectrum
        t = time.perf_counter()
        mz, mean, nused = mean_spectrum(ms.spectra)
        s.note(f"{time.perf_counter() - t:.2f} s, {len(mz)} points, "
               f"{nused} pixels")
        total_ref = float(np.asarray(ms.spectra.inten,
                                     dtype=np.float64).sum())
        total_mean = float(mean.sum() * nused)
        s.check(np.isclose(total_mean, total_ref, rtol=1e-3),
                f"sum(mean)*N = {total_mean:.6g} but total intensity is "
                f"{total_ref:.6g}")

    te_id = None
    with Step(rep, f"{tag}: targeted extraction (top peaks, 5 ppm)") as s:
        out = tool(s, "targeted_extract", mz_values=mzs, tolerance=5)
        te_id = out.result.get("result_id")
        st1 = run_tool(sess, "ion_image_stats",
                       {"mz": mzs[0], "tolerance": 5})
        rows = out.result.get("rows", [])
        if rows and not st1.error:
            tot = [r for r in rows if abs(r.get("mz", -1) - mzs[0]) < 1e-9]
            if tot:
                s.check(np.isclose(tot[0].get("total_intensity", np.nan),
                                   st1.result["total_intensity"],
                                   rtol=1e-6),
                        "targeted_extract and ion_image_stats disagree on "
                        "the total of the same ion")
        s.note(f"{out.result.get('n_images')} images")

    # -- pre-processing matrix --------------------------------------------------
    ref_tot = float(np.asarray(ms.spectra.inten, dtype=np.float64).sum())
    combos = [("tic", None), ("rms", None), ("median", None),
              ("peak", mzs[0]), ("noise+tic", None),
              ("noise+tic+hotspot", None)]
    for name, mzref in combos:
        with Step(rep, f"{tag}: preprocessing {name}") as s:
            ms.reset_preprocessing()
            t = time.perf_counter()
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                # documented order: noise reduction -> normalization ->
                # hotspot removal (normalize() restarts from denoised data)
                if name.startswith("noise"):
                    ms.noise_reduction(0.01)
                norm = ("peak" if name == "peak" else
                        "tic" if "tic" in name else name)
                if name == "peak":
                    ms.normalize("peak", mz0=mzref, tol=mzref * 5e-6 * 2)
                else:
                    ms.normalize(norm)
                if "hotspot" in name:
                    ms.remove_hotspots(99.0)
            dt = time.perf_counter() - t
            if not name.startswith("noise"):
                # repeat once: a large first-versus-second difference means
                # one-off cost (JIT compilation, cold disk cache); equal
                # times mean the work itself is slow on this machine
                t2 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ms.reset_preprocessing()
                    if name == "peak":
                        ms.normalize("peak", mz0=mzref, tol=mzref * 5e-6 * 2)
                    else:
                        ms.normalize(norm)
                s.note(f"repeat run (warm): {time.perf_counter() - t2:.2f} s")
            for w in wl:
                s.note(f"warning: {str(w.message)[:160]}")
            act = ms.get_all_spectra()
            vals = np.asarray(act.inten)
            s.check(np.isfinite(vals).all(), "NaN/inf after processing")
            s.check((vals >= 0).all(), "negative intensities after "
                                       "processing")
            s.note(f"{dt:.2f} s; order: "
                   f"{[e['step'] for e in ms.processing_log]}; "
                   f"unnormalizable: {ms.n_unnormalizable}")
            if norm == "tic" and "noise" not in name:
                # property: mean of non-zero intensities per spectrum is
                # the same constant for every normalizable spectrum
                m = []
                for i in rnd.sample(range(n), min(200, n)):
                    v = np.asarray(act[i][1], dtype=np.float64)
                    nz = v[v > 0]
                    if nz.size:
                        m.append(nz.mean())
                if m:
                    s.check(np.ptp(m) / max(np.mean(m), 1e-12) < 1e-3,
                            "TIC-normalized spectra do not share one "
                            f"mean (spread {np.ptp(m):.3g})")
            if name == "noise+tic+hotspot":
                steps = [e["step"] for e in ms.processing_log]
                s.check(steps == ["noise_reduction", "normalize",
                                  "hotspot_removal"],
                        f"processing log order is {steps}")
                s.check(float(vals.sum()) < ref_tot * 1e6,
                        "implausible total after processing")
            # processed result is reproducible
            sess2 = new_session()
            a = run_tool(sess2, "ion_image_stats", {"mz": mzs[0]})
            b = run_tool(sess2, "ion_image_stats", {"mz": mzs[0]})
            s.check(a.digest == b.digest, "same call, different result")
    ms.reset_preprocessing()
    sess = new_session()                   # back to acquired data
    run_tool(sess, "targeted_extract", {"mz_values": mzs, "tolerance": 5})
    te_id = [k for k in sess.results if k.startswith("targeted")][0]

    # -- segmentation -----------------------------------------------------------
    seg_ids = {}
    methods = ["pca_kmeans"]
    if n <= 10000 or args.thorough:
        methods += ["spatial_ward", "nmf"]
    for method in methods:
        with Step(rep, f"{tag}: segmentation {method} (k=4, seed)") as s:
            a = tool(s, "segment", method=method, k=4, seed=args.seed)
            b = run_tool(sess, "segment", {"method": method, "k": 4,
                                           "seed": args.seed})
            s.check(a.digest == b.digest,
                    "same seed gave a different segmentation")
            seg_ids[method] = a.result.get("result_id")
            seg = a.result.get("segmentation", {})
            s.note(f"summary keys: {list(seg)[:8]}")
            sizes = seg.get("sizes") or seg.get("segment_sizes")
            if sizes:
                s.note(f"segment sizes: {sizes}")
                tot = (sum(sizes.values()) if isinstance(sizes, dict)
                       else sum(sizes))
                s.check(tot <= n and tot >= 0.5 * n,
                        f"segment sizes sum to {tot} for {n} pixels")
    with Step(rep, f"{tag}: k scan") as s:
        out = tool(s, "scan_k", seed=args.seed)
        s.note(f"{out.result.get('criterion')}: "
               f"{str(out.result.get('scores'))[:160]}")

    # -- spatial patterns -------------------------------------------------------
    with Step(rep, f"{tag}: spatial patterns + co-localization") as s:
        out = tool(s, "spatial_patterns", targeted_id=te_id, top_n=40,
                   seed=args.seed)
        res = out.result
        pid = res.get("result_id")
        classes = {}
        for key in ("ions", "classes", "rows", "results"):
            for r in res.get(key, []) if isinstance(res.get(key), list) \
                    else []:
                c = r.get("class") or r.get("pattern")
                if c:
                    classes[c] = classes.get(c, 0) + 1
        if classes:
            s.note(f"class counts: {classes}")
            if len(classes) == 1 and sum(classes.values()) >= 10:
                s.warn("all ions got the same class: thresholds may not "
                       "suit this dataset")
        else:
            s.note(f"result keys: {list(res)}")
        again = run_tool(sess, "spatial_patterns",
                         {"targeted_id": te_id, "top_n": 40,
                          "seed": args.seed})
        s.check(again.digest == out.digest, "patterns are not "
                                            "deterministic")
        if pid and top:
            co = run_tool(sess, "colocalization",
                          {"patterns_id": pid, "mz": mzs[0]})
            s.check(not co.error, f"colocalization error: "
                                  f"{str(co.result)[:160]}")

    with Step(rep, f"{tag}: online annotation is off by default") as s:
        out = run_tool(sess, "annotate_mz", {"mz": mzs[0],
                                             "adduct": "[M+H]+"})
        s.check(out.error, "annotate_mz ran although online queries are "
                           "not allowed")

    # -- cleanup/summary -------------------------------------------------------
    rep.meta[tag]["peak_rss_mb"] = round(peak_mb() or 0)


def write_reports(rep, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, name + ".json")
    mpath = os.path.join(out_dir, name + ".md")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump({"meta": rep.meta, "steps": rep.steps}, f, indent=1)
    bad = [s for s in rep.steps if s["status"] in (FAIL, WARN)]
    lines = ["# MSI-Explorer audit", "",
             f"Run: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
             f"Platform: {rep.meta['environment']['platform']}, "
             f"Python {rep.meta['environment']['python']}", ""]
    lines += ["## Findings", ""]
    if not bad:
        lines.append("No failures or warnings.")
    for s in sorted(bad, key=lambda s: s["status"] != FAIL):
        lines.append(f"* **{s['status']}** {s['step']}")
        lines += [f"    * {d}" for d in s["details"]
                  if d.startswith(("FAIL", "WARN", "EXCEPTION", "  "))][:8]
    lines += ["", "## All steps", "", "| status | step | seconds | RSS MB |",
              "|---|---|---|---|"]
    for s in rep.steps:
        lines.append(f"| {s['status']} | {s['step']} | {s['seconds']} | "
                     f"{s['rss_mb']} |")
    lines += ["", "## Notes per step", ""]
    for s in rep.steps:
        lines.append(f"**{s['step']}**  ")
        lines += [f"- {d}" for d in s["details"]]
    lines += ["", "## Dataset / environment", "", "```",
              json.dumps(rep.meta, indent=1), "```"]
    with open(mpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return mpath, jpath


def compare(rep, baseline_path):
    with open(baseline_path, encoding="utf-8") as f:
        old = {s["step"]: s for s in json.load(f)["steps"]}
    print("\nTiming vs baseline (new / old):")
    for s in rep.steps:
        o = old.get(s["step"])
        if o and o["seconds"] and s["seconds"] is not None:
            r = s["seconds"] / o["seconds"]
            flag = "  <-- slower" if r > 1.3 else (
                "  faster" if r < 0.77 else "")
            print(f"  {s['step'][:60]:60} {r:5.2f}x{flag}")
        if o and o["status"] != s["status"]:
            print(f"  STATUS CHANGED {s['step']}: {o['status']} -> "
                  f"{s['status']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thorough", action="store_true")
    ap.add_argument("--baseline")
    args = ap.parse_args(argv)

    import msi_explorer
    rep = Report()
    rep.meta["environment"] = {
        "platform": platform.platform(), "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1)
        if psutil else None,
        "msi_explorer": getattr(msi_explorer, "__version__", "?"),
        "numpy": np.__version__}
    try:
        import numba
        from numba import config as _nbc
        rep.meta["environment"].update({
            "numba": numba.__version__,
            "numba_threads": numba.get_num_threads(),
            "numba_threading_layer": str(getattr(_nbc, "THREADING_LAYER",
                                                 "default")),
            "numba_cache_dir": str(getattr(_nbc, "CACHE_DIR", "")) or
            "next to the source files"})
    except Exception as exc:                       # numba is optional here
        rep.meta["environment"]["numba"] = f"unavailable ({exc})"
    for i, path in enumerate(args.files, 1):
        print(f"\n=== file{i} ===", flush=True)
        try:
            audit(path, i, args, rep)
        except Exception:                                   # pragma: no cover
            rep.add(f"file{i}: audit crashed", FAIL,
                    details=traceback.format_exc().splitlines()[-6:])
    stamp = time.strftime("%Y%m%d_%H%M%S")
    mpath, jpath = write_reports(rep, args.out, f"audit_{stamp}")
    n_fail = sum(s["status"] == FAIL for s in rep.steps)
    n_warn = sum(s["status"] == WARN for s in rep.steps)
    print(f"\n{len(rep.steps)} steps: {n_fail} FAIL, {n_warn} WARN")
    print(f"Report: {mpath}\nData:   {jpath}")
    if args.baseline:
        compare(rep, args.baseline)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
