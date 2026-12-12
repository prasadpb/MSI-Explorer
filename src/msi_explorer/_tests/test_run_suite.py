"""tools/run_suite.py: runs the tools, collects metrics, compares runs."""
import csv
import importlib.util
import json
import os

from .llm_fixtures import MZ_ALL, MZ_CORE, write_dataset

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools",
                    "run_suite.py")


def _load():
    spec = importlib.util.spec_from_file_location("run_suite", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compare_flags_changes():
    mod = _load()
    prev = {"benchmark.detected": 100, "time.load": 10.0,
            "benchmark.median_ppm": -0.2, "audit.fail": 0}
    cur = {"benchmark.detected": 98, "time.load": 30.0,
           "benchmark.median_ppm": -0.2, "audit.fail": 1, "new.metric": 1}
    flags = {k: f for k, _p, _v, f in mod.compare(prev, cur)}
    assert flags["benchmark.detected"] == "CHANGED"
    assert flags["time.load"] == "SLOWER"
    assert flags["benchmark.median_ppm"] == ""
    assert flags["audit.fail"] == "CHANGED" and flags["new.metric"] == "new"


def test_suite_runs_and_second_run_compares(tmp_path):
    mod = _load()
    f = write_dataset(tmp_path / "d.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mz", "name", "formula"])
        w.writerow([MZ_CORE, "core ion", "C6H12O6"])
        w.writerow([MZ_ALL, "everywhere ion", "C3H6O3"])
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"labelled": f, "database": str(db),
                               "out_dir": str(tmp_path / "rep")}))
    assert mod.main(["--config", str(cfg), "--only", "benchmark"]) == 0
    import time
    time.sleep(1.1)                       # distinct timestamp folder
    assert mod.main(["--config", str(cfg), "--only", "benchmark"]) == 0
    runs = sorted(os.listdir(tmp_path / "rep"))
    assert len(runs) == 2
    md = open(tmp_path / "rep" / runs[-1] / "suite_summary.md",
              encoding="utf-8").read()
    assert "benchmark.detected" in md and "0 flagged" in md
