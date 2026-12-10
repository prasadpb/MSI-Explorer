import numpy as np
import pytest

from msi_explorer._datasets import (DatasetRegistry, acronym, layer_dataset,
                                    layer_name, retag, unique_tag)
from msi_explorer._maldi_ms_data import Maldi_MS
from msi_explorer._compare import (COLUMNS, CompareInput, compare_ions,
                                   rows_to_csv_text)

from .llm_fixtures import AXIS, MZ_ALL, MZ_CORE, MZ_RIM, write_dataset


@pytest.mark.parametrize("name,tag", [
    ("mouse_brain_sagittal_01.imzML", "MBS01"),
    ("LiverControlRun7", "LCR7"),
    ("kidney", "KIDNEY"),
    ("DB1", "DB1"),
    ("Deuterated_mouse_kidney_section_replicate_12", "DMKS12"),
    ("a-very-long-single-wordname", "AVLSW"),
    ("___", "D"),
    ("C:\\data\\Kidney_D2O.imzML", "KDO2"),
])
def test_acronym(name, tag):
    got = acronym(name)
    assert got == tag and len(got) <= 6


def test_unique_tags_and_layer_names():
    assert unique_tag("D1", ["D1"]) == "D2"
    assert unique_tag("D1", []) == "D1"
    assert unique_tag("MBS01", ["MBS01"]) == "MBS02"
    assert unique_tag("KIDNEY", ["KIDNEY"]) == "KIDNE2"
    assert unique_tag("D9", ["D9", "D10"]) == "D11"
    assert unique_tag("ABC", ["ABC", "ABC2"]) == "ABC3"
    assert unique_tag("ABC", ["ABC"]) == "ABC2"
    assert layer_name("m/z 119.956 - 120.156", "D1") == \
        "m/z 119.956 - 120.156 @D1"
    assert layer_name("x", None) == "x"
    assert retag("m/z 1 @D1", "D1", "KID") == "m/z 1 @KID"
    assert retag("m/z 1 @D1 [1]", "D1", "KID") == "m/z 1 @KID [1]"
    assert retag("m/z 1 @D10", "D1", "KID") == "m/z 1 @D10"   # no prefix hit
    assert layer_dataset({"dataset": "D1"}) == "D1"
    assert layer_dataset({}) is None


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    d = tmp_path_factory.mktemp("two")
    a = write_dataset(d / "mouse_kidney_control_01.imzML", nx=14, ny=10,
                      seed=1)
    b = write_dataset(d / "mouse_kidney_treated_02.imzML", nx=18, ny=9,
                      seed=2)
    return a, b


def test_registry_lifecycle(two):
    a, b = two
    reg = DatasetRegistry()
    da = reg.add(Maldi_MS(a), a)
    db = reg.add(Maldi_MS(b), b)
    assert (da.tag, db.tag) == ("MKC01", "MKT02")
    assert reg.active_tag == "MKT02" and len(reg) == 2
    assert reg.find_path(a) is da and reg.find_path(a + "x") is None
    assert da.shape == (10, 14) and da.n_spectra == 140 and da.nbytes > 0
    reg.set_active("MKC01")
    assert reg.active is da
    with pytest.raises(KeyError):
        reg.set_active("nope")
    reg.rename("MKC01", "CTRL")
    assert reg.tags == ["CTRL", "MKT02"] and reg.active_tag == "CTRL"
    for bad in ("", "TOOLONGTAG", "a b", "MKT02"):
        with pytest.raises(ValueError):
            reg.rename("CTRL", bad)
    reg.rename("CTRL", "CTRL")                       # no-op is allowed
    gone = reg.remove("CTRL")
    assert gone.tag == "CTRL" and reg.active_tag == "MKT02"
    reg.remove("MKT02")
    assert reg.active is None and len(reg) == 0
    # same acronym twice -> unique tags
    r2 = DatasetRegistry()
    assert r2.add(Maldi_MS(a), a).tag == "MKC01"
    assert r2.add(Maldi_MS(a), a).tag.startswith("MKC0")
    assert len(set(r2.tags)) == 2


def inputs(two, norm_b="original"):
    a, b = two
    out = []
    for tag, path, norm in (("A", a, "original"), ("B", b, norm_b)):
        ms = Maldi_MS(path)
        out.append(CompareInput(
            tag, tag, ms.get_all_spectra(), ms.coordinates,
            (int(ms.p.imzmldict["max count of pixels y"]),
             int(ms.p.imzmldict["max count of pixels x"])), norm,
            "none" if norm == "original" else f"normalize ({norm})"))
    return out


def test_compare_values_and_shared_limits(two):
    ins = inputs(two)
    res = compare_ions(ins, [MZ_CORE, MZ_RIM, MZ_ALL, 9999.0], tol=5)
    assert res.tags == ["A", "B"]
    assert res.images["A"].shape == (4, 10, 14)
    assert res.images["B"].shape == (4, 9, 18)
    rows = {(r["m/z"], r["dataset"]): r for r in res.rows}
    # MZ_ALL is ~100 everywhere in both datasets
    for t in "AB":
        r = rows[(MZ_ALL, t)]
        assert 80 < r["mean_intensity"] < 125 and r["coverage"] > 0.99
    # core ion: left half only -> about half the pixels
    assert 0.35 < rows[(MZ_CORE, "A")]["coverage"] < 0.65
    # outside the acquired range: None, not zero, and a warning
    r = rows[(9999.0, "A")]
    assert r["in_range"] is False and r["total_intensity"] is None
    assert any("outside the acquired range" in w for w in res.warnings)
    # shared limit per ion >= every dataset's own percentile
    assert res.limits.shape == (4,) and (res.limits > 0).all()
    assert res.limits[2] >= 80
    # mass offset is tiny: peaks sit on the axis points
    assert abs(rows[(MZ_ALL, "A")]["mass_offset_ppm"]) < 2
    # no normalization anywhere -> explicit warning
    assert any("No normalization" in w for w in res.warnings)
    csv = rows_to_csv_text(res.rows)
    assert csv.splitlines()[0] == ",".join(COLUMNS)
    assert len(csv.splitlines()) == 1 + len(res.rows)


def test_compare_warns_when_processing_differs_and_validates(two):
    res = compare_ions(inputs(two, norm_b="tic"), [MZ_ALL], tol=5,
                       offsets=False)
    assert any("processed differently" in w for w in res.warnings)
    assert all(r["mass_offset_ppm"] is None for r in res.rows)
    with pytest.raises(ValueError, match="at least two"):
        compare_ions(inputs(two)[:1], [MZ_ALL])
    with pytest.raises(ValueError, match="No m/z"):
        compare_ions(inputs(two), [])
    with pytest.raises(ValueError, match="unit"):
        compare_ions(inputs(two), [MZ_ALL], unit="mmu")


def test_compare_detects_calibration_offset(tmp_path):
    """a +30 ppm shifted axis shows up in mass_offset_ppm"""
    from pyimzml.ImzMLWriter import ImzMLWriter
    paths = []
    for k, shift in enumerate((0.0, 30e-6)):
        p = str(tmp_path / f"s{k}.imzML")
        with ImzMLWriter(p, mz_dtype=np.float64, intensity_dtype=np.float32,
                         mode="processed", spec_type="centroid") as w:
            for y in range(4):
                for x in range(4):
                    mz = np.array([300.0, MZ_ALL * (1 + shift), 500.0])
                    w.addSpectrum(mz, np.array([5, 100.0, 7], np.float32),
                                  (x + 1, y + 1, 1))
        paths.append(p)
    ins = []
    for k, p in enumerate(paths):
        ms = Maldi_MS(p)
        ins.append(CompareInput(f"S{k}", f"s{k}", ms.get_all_spectra(),
                                ms.coordinates, (4, 4)))
    res = compare_ions(ins, [MZ_ALL], tol=50)
    off = {r["dataset"]: r["mass_offset_ppm"] for r in res.rows}
    assert abs(off["S0"]) < 0.5 and 25 < off["S1"] < 35
    # 30 ppm spread > tolerance/2 (25 ppm): the calibration warning fires
    assert any("Mass offsets" in w for w in res.warnings)
