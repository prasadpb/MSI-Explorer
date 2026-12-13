"""Smoke test of tools/benchmark_database.py on a simulated dataset."""
import csv
import importlib.util
import json
import os

import numpy as np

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
    rep, base = mod.run(f, str(db), str(tmp_path / "out"), min_pixels=10, log=lambda *_: 0)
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
    assert os.path.exists(base + "_mask.png")
    assert os.path.exists(base + "_ions.png")


def test_labelled_family_mid(tmp_path):
    mod = _load()
    assert mod.family("Glutamate_M1") == ("Glutamate", 1)
    assert mod.family("Glutamate") == (None, None)
    # first-order natural M1/M0 of glucose is about 6.6 %
    assert 0.06 < mod.natural_m1("C6H12O6") < 0.075
    assert abs(mod.natural_d("C6H12O6") - 12 * 0.000115) < 1e-12
    # Orbitrap-like resolution: FWHM in ppm grows with sqrt(m/z)
    assert abs(mod.fwhm_ppm(200, 120000) - 1e6 / 120000) < 1e-9
    assert mod.fwhm_ppm(800, 120000) > mod.fwhm_ppm(200, 120000)


def test_labelled_family_report(tmp_path):
    mod = _load()
    f = write_dataset(tmp_path / "d.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([MZ_CORE, "Glu_M0", "C5H9NO4"])
        w.writerow([MZ_RIM, "Glu_M1", "C5D1H8NO4"])
        w.writerow([MZ_ALL, "Other", "C3H6O3"])
    rep, base = mod.run(f, str(db), str(tmp_path / "o"), min_pixels=10, log=lambda *_: 0)
    fam = rep["labelled_families"]
    assert len(fam) == 1 and fam[0]["isotopologues"] == [0, 1]
    assert abs(sum(fam[0]["mid_on_tissue"]) - 1) < 1e-9
    expected = (2.01410177812 - 1.00782503207 - 1.00335483) / MZ_CORE * 1e6
    assert abs(fam[0]["D_vs_13C_separation_ppm"] - expected) < 0.06
    assert "Labelled families" in open(base + ".md", encoding="utf-8").read()


def test_isobaric_neighbours_flagged_and_prominence_finite(tmp_path):
    mod = _load()
    f = write_dataset(tmp_path / "d.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([MZ_CORE, "A", "C5H9NO4"])
        w.writerow([MZ_CORE * (1 + 6e-6), "B", "C5H9NO4"])   # within 2 FWHM
        w.writerow([MZ_ALL, "C", "C3H6O3"])
    rep, _ = mod.run(f, str(db), str(tmp_path / "o"), min_pixels=10, log=lambda *_: 0)
    by = {r["name"]: r for r in rep["rows"]}
    assert by["A"]["interferers"] and by["B"]["interferers"]
    assert not by["C"]["interferers"]
    assert all(np.isfinite(r["snr"]) for r in rep["rows"])
    assert rep["tissue_mask"]["tissue_pixels"] > 0


def test_tissue_mask_robust_to_heavy_tailed_hotspots():
    """Regressions: Otsu on log(sum) marked 96 % of an off-tissue-rich image;
    the sum of normalised images kept only the strongest ions' regions."""
    mod = _load()
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:80, :60]
    truth = ((yy - 40) / 32.0) ** 2 + ((xx - 30) / 22.0) ** 2 < 1
    core = ((yy - 40) / 8.0) ** 2 + ((xx - 30) / 6.0) ** 2 < 1
    acquired = np.ones((80, 60), bool)
    net = []
    for k in range(8):
        im = truth * rng.gamma(2, 50, truth.shape)
        if k < 3:                      # strong ions only in the core
            im = core * rng.gamma(2, 5000, truth.shape)
        im[40, 30] += 1e6 * (k + 1)               # extreme hot spot
        im += (~truth) * rng.gamma(1, 0.5, truth.shape) * (rng.random(
            truth.shape) < 0.05)                  # sparse off-tissue noise
        net.append(im)
    net = np.array(net)
    thr = [5.0] * len(net)
    mask, _ = mod.build_tissue_mask(net, list(range(8)), acquired, thr)
    inter = (mask & truth).sum()
    union = (mask | truth).sum()
    assert inter / union > 0.85


def test_decoys_avoid_entries_and_rate_is_reported(tmp_path):
    mod = _load()
    rng = np.random.default_rng(0)
    entries = np.array([MZ_CORE, MZ_RIM, MZ_ALL])
    dec = mod.make_decoys(entries, 5, rng)
    assert len(dec) == 15
    for d in dec:
        assert np.min(np.abs(entries - d) / d * 1e6) > 25
    f = write_dataset(tmp_path / "d.imzML", nx=20, ny=12)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        for m, n in zip(entries, ("a", "b", "c")):
            w.writerow([m, n, "C3H6O3"])
    rep, base = mod.run(f, str(db), str(tmp_path / "o"), min_pixels=10,
                        log=lambda *_: 0)
    assert rep["decoys"]["n_decoys"] == 12
    assert 0 <= rep["decoys"]["pass_all_criteria"] <= 1
    md = open(base + ".md", encoding="utf-8").read()
    assert "Target-decoy" in md
    assert "Distinct peaks" in md and "Weak tier" in md
    assert rep["detection"]["n_distinct_peaks_detected"] <= rep["detection"]["n_detected"]
