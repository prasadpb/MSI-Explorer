#!/usr/bin/env python
"""One-command regression suite on local data, with comparison to the last run.

    python tools/run_suite.py --config local_config.json [--only audit,benchmark]

Runs (each only if its inputs are configured): the audit, the database
benchmark, the label-enrichment correction and the anatomy benchmark. Every
tool is started as a separate process with an argument list (no shell, so no
redirection accidents), its console output is kept in a log file, and the key
numbers are collected into ``summary.json`` / ``suite_summary.md`` inside
``<out_dir>/<timestamp>/``. The summary compares with the previous run and
flags changes (counts, fractions, timings > 1.5x and > 5 s slower).

The config (``local_config.json``, never committed; copy
``local_config.example.json``) holds the paths. Nothing here writes to the
data files, and the reports hold no raw data (read them before sharing).
"""
import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ALL = ("audit", "benchmark", "enrichment", "anatomy")


def newest(folder, pattern):
    files = sorted(glob.glob(os.path.join(folder, pattern)),
                   key=os.path.getmtime)
    return files[-1] if files else None


def run_tool(name, args, out_dir, run_dir):
    """Start one tool; returns (return code, seconds, log path)."""
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               QT_QPA_PLATFORM="offscreen")
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable] + args, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       env=env)
    sec = time.perf_counter() - t0
    log = os.path.join(run_dir, f"{name}.log")
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"# {name}: exit {p.returncode}, {sec:.1f} s\n")
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return p.returncode, sec, log


def metrics_audit(path):
    d = json.load(open(path, encoding="utf-8"))
    st = d["steps"]
    m = {"audit.fail": sum(s["status"] == "FAIL" for s in st),
         "audit.warn": sum(s["status"] == "WARN" for s in st),
         "audit.total_s": round(sum(s["seconds"] for s in st), 1)}
    for s in st:
        m[f"time.{s['step']}"] = round(s["seconds"], 2)
    return m


def metrics_benchmark(path):
    d = json.load(open(path, encoding="utf-8"))
    det, dec = d["detection"], d["decoys"]
    return {"benchmark.detected": det["n_detected"],
            "benchmark.tested": det["n_tested"],
            "benchmark.distinct_peaks": det.get("n_distinct_peaks_detected"),
            "benchmark.median_ppm": det["median_ppm"],
            "benchmark.mad_ppm": det["mad_ppm"],
            "benchmark.decoy_pass_all": dec["pass_all_criteria"]}


def metrics_enrichment(path):
    d = json.load(open(path, encoding="utf-8"))
    m = {}
    for r in d["families"]:
        if "skipped" not in r:
            m[f"enrichment.{r['family']}.corrected"] = \
                r["corrected_fraction_labelled"]
    return m


def metrics_anatomy(path):
    d = json.load(open(path, encoding="utf-8"))
    m = {"anatomy.dice": d["registration"]["dice"]}
    s = d.get("segmentation", {})
    for k in ("ari", "nmi"):
        if k in s:
            m[f"anatomy.{k}"] = s[k]
    return m


def compare(prev, cur):
    """Rows (key, previous, current, flag) for every metric in ``cur``."""
    rows = []
    for k, v in cur.items():
        p = prev.get(k) if prev else None
        flag = ""
        if p is None:
            flag = "new"
        elif isinstance(v, (int, float)) and isinstance(p, (int, float)):
            if k.startswith("time."):
                if v > 1.5 * p and v - p > 5:
                    flag = "SLOWER"
                elif p > 1.5 * v and p - v > 5:
                    flag = "faster"
            elif k.startswith("audit."):
                if v != p:
                    flag = "CHANGED"
            elif isinstance(v, int) and isinstance(p, int):
                if v != p:
                    flag = "CHANGED"
            elif abs(v - p) > 0.01 * max(1.0, abs(p)):
                flag = "CHANGED"
        rows.append((k, p, v, flag))
    return rows


def write_summary(path, stamp, results, rows):
    L = [f"# Suite run {stamp}", "", "## Steps", "",
         "| step | exit | seconds | log |", "|---|---|---|---|"]
    for name, (rc, sec, log) in results.items():
        L.append(f"| {name} | {rc} | {sec:.0f} | {os.path.basename(log)} |")
    flagged = [r for r in rows if r[3] and r[3] not in ("new", "faster")]
    L += ["", f"## Changes versus the previous run ({len(flagged)} flagged)",
          "", "| metric | previous | now | flag |", "|---|---|---|---|"]
    for k, p, v, f in rows:
        if f or not k.startswith("time."):
            L.append(f"| {k} | {p} | {v} | {f} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="local_config.json")
    ap.add_argument("--only", help="comma list of: " + ",".join(ALL))
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config, encoding="utf-8"))
    only = set(a.only.split(",")) if a.only else set(ALL)
    base = cfg.get("out_dir", "reports_local")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, stamp)
    os.makedirs(run_dir, exist_ok=True)
    prev_dirs = sorted(d for d in glob.glob(os.path.join(base, "2*"))
                       if os.path.isdir(d) and d != run_dir)
    prev = {}
    if prev_dirs and os.path.exists(os.path.join(prev_dirs[-1],
                                                 "summary.json")):
        prev = json.load(open(os.path.join(prev_dirs[-1], "summary.json"),
                              encoding="utf-8"))["metrics"]
    lab, ctl, db = cfg.get("labelled"), cfg.get("control"), cfg.get("database")
    results, metrics = {}, {}

    def step(name, args, folder, pattern, extract):
        out = os.path.join(run_dir, folder)
        rc, sec, log = run_tool(name, args + ["--out", out], out, run_dir)
        results[name] = (rc, sec, log)
        print(f"{name}: exit {rc}, {sec:.0f} s")
        f = newest(out, pattern)
        if rc == 0 and f:
            try:
                metrics.update(extract(f))
            except Exception as exc:       # keep going, report in the log
                print(f"  could not read {f}: {exc}")
        return out

    t = os.path.join(HERE, "{}.py")
    bench_out = None
    if "audit" in only and lab:
        step("audit", [t.format("audit_dataset"), lab], "audit",
             "audit_*.json", metrics_audit)
    if "benchmark" in only and lab and db:
        extra = ["--roi-mask", cfg["roi_mask"]] if cfg.get("roi_mask") else []
        bench_out = step("benchmark",
                         [t.format("benchmark_database"), lab, db] + extra,
                         "benchmark", "benchmark_*.json", metrics_benchmark)
    if "enrichment" in only and lab and ctl and db:
        step("enrichment", [t.format("label_enrichment"), lab, ctl, db],
             "enrichment", "enrichment_*.json", metrics_enrichment)
    if "anatomy" in only and lab and cfg.get("he_image"):
        roi = cfg.get("roi_mask") or (newest(bench_out, "*_roi_for_editing.png")
                                      if bench_out else None)
        args = [t.format("benchmark_anatomy"), cfg["he_image"], lab]
        if roi:
            args += ["--roi-mask", roi]
        if cfg.get("regions") and os.path.exists(cfg["regions"]):
            args += ["--regions", cfg["regions"]]
            csv_ = newest(bench_out, "benchmark_*.csv") if bench_out else None
            if csv_:
                args += ["--ions", csv_]
        step("anatomy", args, "anatomy", "anatomy_*.json", metrics_anatomy)

    rows = compare(prev, metrics)
    with open(os.path.join(run_dir, "summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"stamp": stamp, "metrics": metrics,
                   "steps": {k: {"exit": v[0], "seconds": round(v[1], 1)}
                             for k, v in results.items()}}, fh, indent=1)
    write_summary(os.path.join(run_dir, "suite_summary.md"), stamp, results,
                  rows)
    print(f"summary: {os.path.join(run_dir, 'suite_summary.md')}")
    return 0 if all(r[0] == 0 for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
