"""Smoke test of tools/benchmark_database.py on a simulated dataset."""
import csv
import importlib.util
import json
import os

from .llm_fixtures import MZ_ALL, MZ_CORE, MZ_RIM, write_dataset

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools",
                    "benchmark_database.py")


def _load():
    spec = importlib.util.spec_from_file_location("benchmark_database", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_finds_known_ions_and_misses_absent_one(tmp_path):
    mod = _load()
    f = write_dataset(tmp_path / "secret_name.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mz", "name", "formula"])
        w.writerow([MZ_CORE, "core ion", "C6H12O6"])
        w.writerow([MZ_RIM, "rim ion", "C5H9NO4"])
        w.writerow([MZ_ALL, "everywhere ion", "C3H6O3"])
        w.writerow([MZ_ALL + 0.0001, "near duplicate", "C3H6O3"])
        w.writerow([400.2222, "absent ion", "C6H12O6"])
    rep, base = mod.run(f, str(db), str(tmp_path / "out"), log=lambda *_: 0)
    by = {r["name"]: r for r in rep["rows"]}
    assert by["core ion"]["detected"] and by["rim ion"]["detected"]
    assert by["everywhere ion"]["detected"]
    assert not by["absent ion"]["detected"]
    assert abs(by["core ion"]["ppm"]) < 5
    assert rep["database"]["same_mz_within_tol"]
    # core ion lives in the left half only
    assert by["core ion"]["tissue_pixel_fraction_positive"] < 0.8
    text = "".join(open(base + ext, encoding="utf-8").read()
                   for ext in (".md", ".json", ".csv"))
    assert "secret_name" not in text and str(tmp_path) not in text
    assert os.path.exists(base + ".png")


def test_labelled_family_mid(tmp_path):
    mod = _load()
    assert mod.family("Glutamate_M1") == ("Glutamate", 1)
    assert mod.family("Glutamate") == (None, None)
    # first-order natural M1/M0 of glucose is about 6.6 %
    assert 0.06 < mod.natural_m1("C6H12O6") < 0.075


def test_labelled_family_report(tmp_path):
    mod = _load()
    f = write_dataset(tmp_path / "d.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([MZ_CORE, "Glu_M0", "C5H9NO4"])
        w.writerow([MZ_RIM, "Glu_M1", "C5D1H8NO4"])
        w.writerow([MZ_ALL, "Other", "C3H6O3"])
    rep, base = mod.run(f, str(db), str(tmp_path / "o"), log=lambda *_: 0)
    fam = rep["labelled_families"]
    assert len(fam) == 1 and fam[0]["isotopologues"] == [0, 1]
    assert abs(sum(fam[0]["mid_on_tissue"]) - 1) < 1e-9
    expected = (2.01410177812 - 1.00782503207 - 1.00335483) / MZ_CORE * 1e6
    assert abs(fam[0]["D_vs_13C_M1_separation_ppm"] - expected) < 0.06
    assert "Labelled families" in open(base + ".md", encoding="utf-8").read()
