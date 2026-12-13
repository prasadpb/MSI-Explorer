"""Smoke test of tools/audit_dataset.py on a simulated dataset."""
import importlib.util
import json
import os

from .llm_fixtures import write_dataset

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools",
                    "audit_dataset.py")


def test_audit_runs_clean_and_writes_reports(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("audit_dataset", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = write_dataset(tmp_path / "secret_name.imzML", nx=20, ny=12)
    out = tmp_path / "out"
    rc = mod.main([f, "--out", str(out)])
    assert rc == 0
    reports = sorted(p.name for p in out.iterdir())
    assert len(reports) == 2 and {r.split(".")[-1] for r in reports} == {
        "md", "json"}
    data = json.loads((out / [r for r in reports if r.endswith(".json")][0]
                       ).read_text())
    statuses = {s["status"] for s in data["steps"]}
    assert "FAIL" not in statuses and len(data["steps"]) >= 19
    text = "".join(p.read_text() for p in out.iterdir())
    assert "repeat run (warm)" in text and "numba_threads" in text
    assert "secret_name" not in text and str(tmp_path) not in text
    # baseline comparison runs
    mod.main([f, "--out", str(out), "--baseline",
              str(out / [r for r in reports if r.endswith(".json")][0])])
    assert "Timing vs baseline" in capsys.readouterr().out
