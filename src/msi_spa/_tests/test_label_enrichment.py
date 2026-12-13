"""tools/label_enrichment.py: natural-abundance correction with a control."""
import csv
import importlib.util
import json
import os

import numpy as np
from pyimzml.ImzMLWriter import ImzMLWriter

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools",
                    "label_enrichment.py")
M0 = 215.0328
DH = 2.01410177812 - 1.00782503207


def _load():
    spec = importlib.util.spec_from_file_location("label_enrichment", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, amps, nx=30, ny=20, seed=1, extra=None):
    """amps = signal at M0, M1, M2 (list); extra = {k: amp} added peaks."""
    rng = np.random.default_rng(seed)
    with ImzMLWriter(str(path), mz_dtype=np.float64,
                     intensity_dtype=np.float32, mode="processed",
                     spec_type="centroid") as w:
        for y in range(ny):
            for x in range(nx):
                f = 0.8 + 0.4 * rng.random()
                mz, it = [], []
                allamp = dict(enumerate(amps))
                for k, a in (extra or {}).items():
                    allamp[k] = allamp.get(k, 0) + a
                for k in range(3):
                    c = M0 + k * DH
                    for off in (-30e-6, 0.0, 30e-6):
                        mz.append(c * (1 + off))
                        base = rng.gamma(2.0, 0.4)
                        it.append(base + (allamp.get(k, 0) * f
                                          if off == 0 else 0.0))
                w.addSpectrum(np.array(mz), np.array(it), (x + 1, y + 1, 1))
    return str(path)


def test_correct_forward_substitution_exact():
    mod = _load()
    r = np.array([1, 0.1, 0.01])
    true = np.array([100.0, 20.0, 5.0])
    obs = np.array([true[0], true[1] + true[0] * 0.1,
                    true[2] + true[1] * 0.1 + true[0] * 0.01])
    got, nclip = mod.correct(obs, r)
    assert np.allclose(got, true) and nclip == 0
    got, nclip = mod.correct([10.0, 0.5, 0.0], r)    # M1 below natural
    assert nclip >= 1 and (got >= 0).all()


def test_natural_ratios_match_first_order():
    mod = _load()
    r = mod.natural_ratios(12, 2)
    assert abs(r[1] - 12 * 0.000115) < 5e-6 and r[2] < 1e-5


def test_end_to_end_recovers_truth_and_flags_interference(tmp_path):
    mod = _load()
    r1 = 12 * 0.000115
    lab = _write(tmp_path / "lab.imzML", [1000, 250 + 1000 * r1,
                                           60 + 250 * r1], seed=1)
    ctl = _write(tmp_path / "ctl.imzML", [1000, 1000 * r1, 0.0], seed=2)
    db = tmp_path / "db.csv"
    with open(db, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mz", "name", "formula"])
        w.writerow([M0, "Foo_M0", "C6H12O6"])
        w.writerow([M0 + DH, "Foo_M1", "C6D1H11O6"])
        w.writerow([M0 + 2 * DH, "Foo_M2", "C6D2H10O6"])
    rep, base = mod.run(lab, ctl, str(db), str(tmp_path / "o"),
                        min_pixels=20, n_boot=40, log=lambda *_: 0)
    fam = rep["families"][0]
    truth = 310 / 1310
    assert abs(fam["corrected_fraction_labelled"] - truth) < 0.01
    assert fam["ci95"][0] <= fam["corrected_fraction_labelled"] <= fam["ci95"][1]
    assert fam["used"] == [0, 1, 2]
    md = open(base + ".md", encoding="utf-8").read()
    assert "Limits" in md and "tracer purity" in md
    assert os.path.exists(base + "_maps.png")
    assert json.load(open(base + ".json"))["families"][0]["family"] == "Foo"

    # control with a strong peak in the M2 window: excluded, not corrected
    ctl2 = _write(tmp_path / "ctl2.imzML", [1000, 1000 * r1, 0.0], seed=3,
                  extra={2: 300.0})
    rep2, _ = mod.run(lab, ctl2, str(db), str(tmp_path / "o2"),
                      min_pixels=20, n_boot=10, log=lambda *_: 0)
    st = {x["name"]: x["status"] for x in rep2["families"][0]["isotopologues"]}
    assert st["Foo_M2"].startswith("excluded")
    assert rep2["families"][0]["used"] == [0, 1]
