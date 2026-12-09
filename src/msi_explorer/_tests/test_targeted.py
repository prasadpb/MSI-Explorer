"""Headless tests for batch ion images and the dataset summary."""
import numpy as np
import pytest

from msi_explorer._summary import (
    NOT_RECORDED,
    dataset_summary,
    metadata_summary,
    spectra_summary,
)
from msi_explorer._targeted import batch_ion_images, rank_targets

FILENAME = "src/msi_explorer/_tests/data/Example_Processed.imzML"


def _tiny():
    spectra = [
        [np.array([100.0, 100.5, 101.0]), np.array([1.0, 2.0, 4.0])],
        [np.array([100.0, 101.0, 102.0]), np.array([8.0, 16.0, 32.0])],
    ]
    coords = [(1, 1, 1), (2, 1, 1)]  # two pixels in one row
    return spectra, coords


def test_batch_matches_hand_computed_sums_da():
    spectra, coords = _tiny()
    imgs = batch_ion_images(spectra, coords, [100.25, 101.0, 500.0], 0.3)
    assert imgs.shape == (3, 1, 2)
    assert imgs[0].tolist() == [[1.0 + 2.0, 8.0]]      # 99.95..100.55
    assert imgs[1].tolist() == [[4.0, 16.0]]           # 100.7..101.3: only 101.0
    assert imgs[2].tolist() == [[0.0, 0.0]]            # outside the data


def test_batch_ppm_equals_equivalent_da():
    spectra, coords = _tiny()
    a = batch_ion_images(spectra, coords, [101.0], 5000.0, unit="ppm")
    b = batch_ion_images(spectra, coords, [101.0], 0.505, unit="Da")
    assert np.array_equal(a, b)


@pytest.mark.parametrize("mz,tol", [(328.9, 0.25), (250.0, 0.1), (500.3, 0.05)])
def test_batch_matches_get_ion_image_on_example(mz, tol):
    from msi_explorer import napari_get_reader

    ms = napari_get_reader(FILENAME)(FILENAME)
    expected = ms.get_ion_image(mz, tol)
    got = batch_ion_images(ms.get_all_spectra(), ms.coordinates, [mz], tol)[0]
    assert np.allclose(got, expected)


def test_rank_targets_top_n_and_dropped_count():
    imgs = np.zeros((4, 2, 2))
    imgs[0] += 1            # total 4, coverage 1.0
    imgs[1, 0, 0] = 100     # total 100, coverage 0.25
    imgs[2] += 5            # total 20, coverage 1.0
    keep, dropped, total, coverage = rank_targets(imgs, by="total", top_n=2)
    assert keep.tolist() == [1, 2] and dropped == 2
    assert total.tolist() == [4, 100, 20, 0]
    keep, dropped, _, _ = rank_targets(imgs, by="coverage", top_n=1)
    assert keep.tolist() == [0] and dropped == 3


def test_spectra_summary_values():
    spectra, _ = _tiny()
    out = spectra_summary(spectra, {"max count of pixels x": 2,
                                    "max count of pixels y": 1})
    assert out["pixels"] == 2
    assert out["image size (x, y)"] == (2, 1)
    assert out["m/z range"] == (100.0, 102.0)
    assert out["m/z points per spectrum (min/median/max)"] == (3, 3, 3)
    assert out["peaks per spectrum, nonzero (median)"] == 3


def test_metadata_summary_parses_and_falls_back():
    meta = {
        "file_description": {"continuous": True, "source_files": {
            "sf1": {"name": "a.raw", "type": "sourceFile"}}},
        "referenceable_param_groups": {"s": {"positive scan": True}},
        "instrument_configurations": {"c": {
            "type": "instrumentConfiguration", "id": "c", "Orbitrap Elite": True,
            "components": [
                {"type": "source", "matrix-assisted laser desorption ionization": True},
                {"type": "analyzer", "orbitrap": True},
                {"type": "detector", "inductive detector": True},
            ]}},
        "softwares": {"x": {"id": "x", "version": "1.0"}},
    }
    out = metadata_summary(meta)
    assert out["ionization polarity"] == "positive"
    assert out["data mode"] == "continuous"
    assert out["instrument"] == "Orbitrap Elite"
    assert out["ion source"] == "matrix-assisted laser desorption ionization"
    assert out["mass analyzer"] == "orbitrap"
    assert out["source file"] == "a.raw" and out["software"] == "x 1.0"
    empty = metadata_summary({})
    assert empty["ionization polarity"] == NOT_RECORDED
    assert empty["instrument"] == NOT_RECORDED


def test_dataset_summary_example_file():
    from msi_explorer import napari_get_reader

    out = dataset_summary(napari_get_reader(FILENAME)(FILENAME))
    assert out["pixels"] == 9 and out["image size (x, y)"] == (3, 3)
    assert out["spectrum type"] == "profile"
    assert out["ionization polarity"] == "negative"
    assert out["m/z range"] == (100.0833, 799.9167)


def test_chunked_accumulation_equals_single_pass():
    spectra, coords = _tiny()
    full = batch_ion_images(spectra, coords, [100.25, 101.0], 0.3)
    acc = np.zeros_like(full)
    for s, c in zip(spectra, coords):
        acc += batch_ion_images([s], [c], [100.25, 101.0], 0.3, shape=(1, 2))
    assert np.array_equal(acc, full)


def test_table_rows():
    from msi_explorer._targeted import table_rows

    rows = table_rows(
        keep=[1, 0], targets=["100.0", "200.0"],
        annotations={"200.0": [("Glc", "C6H12O6")]}, adduct="M + H",
        total=np.array([1.0, 9.0]), coverage=np.array([0.5, 1.0]), n_pixels=4,
    )
    assert rows[0]["rank"] == 1 and rows[0]["m/z"] == 200.0
    assert rows[0]["name"] == "Glc" and rows[0]["pixels detected"] == 4
    assert rows[1]["name"] == "" and rows[1]["pixels detected"] == 2


def test_split_by_range_partitions_targets():
    from msi_explorer._targeted import split_by_range

    inside, outside = split_by_range(["120.5", "837.5318", "553.25", 90.0],
                                     (100.5, 553.2), margin=0.1)
    assert inside == [0, 2] and outside == [1, 3]
    assert split_by_range(["1"], None) == ([], [0])
