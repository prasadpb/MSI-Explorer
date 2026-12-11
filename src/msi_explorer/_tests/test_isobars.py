import numpy as np

from msi_explorer._isobars import find_interferences, fwhm_ppm


def test_duplicate_isomer_isobar_and_clean():
    mz = [132.0302, 132.0302, 146.0459, 146.0459, 217.0453, 217.0484, 300.0]
    names = ["Asp", "Asp", "Glu", "Gln-like", "Glc+Cl D2", "Mannitol+Cl",
             "far"]
    forms = ["C4H7NO4", "C4H7NO4", "C5H9NO4", "C5H9NO4", "C6D2H10O6",
             "C6H14O6", "C1"]
    r = find_interferences(mz, names, forms, tol_ppm=5, rp200=120000)
    assert r[0]["kind"] == "duplicate" and r[1]["kind"] == "duplicate"
    assert r[2]["kind"] == "isomer" and r[3]["kind"] == "isomer"
    assert r[4]["kind"] == "isobar" and r[5]["kind"] == "isobar"
    assert abs(r[4]["neighbours"][0][1] - 14.3) < 0.2
    assert r[6]["kind"] == "" and r[6]["text"] == ""


def test_without_resolving_power_only_tolerance_window():
    # 8 ppm <= 2 x tol -> isobar when RP is unknown
    r = find_interferences([200.0, 200.0 * (1 + 8e-6)], tol_ppm=5)
    assert r[0]["kind"] == "isobar"
    r = find_interferences([200.0, 200.0 * (1 + 12e-6)], tol_ppm=5)
    assert r[0]["kind"] == ""


def test_fwhm_scaling():
    assert abs(fwhm_ppm(200, 120000) - 1e6 / 120000) < 1e-9
    assert fwhm_ppm(800, 120000) > fwhm_ppm(200, 120000)
