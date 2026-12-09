"""pytest program for the class Maldi_MS in the module _maldi_ms_data.py"""
import numpy as np
import pytest
from msi_explorer import napari_get_reader

FILENAME = "src/msi_explorer/_tests/data/Example_Processed.imzML"
reader_function = napari_get_reader(FILENAME)
maldi_ms = reader_function(FILENAME)


def test_init():
    type1 = str(type(maldi_ms))
    assert type1 == "<class 'msi_explorer._maldi_ms_data.Maldi_MS'>"


def test_check_i():
    i = maldi_ms.check_i(23)
    assert i == 8


def test_get_spectrum():
    spec = maldi_ms.get_spectrum(3)
    assert len(spec[0]) == 8399
    assert len(spec[1]) == 8399
    assert spec[0][5] == 100.5


def test_get_num_spectra():
    num = maldi_ms.get_num_spectra()
    assert num == 9


def test_get_index():
    index = maldi_ms.get_index(2, 2)
    assert index == 4


def test_get_coordinates():
    coord = maldi_ms.get_coordinates(4)
    assert coord == (2, 2, 1)


def test_get_ion_image():
    image = maldi_ms.get_ion_image(328.9, 0.25)
    image = image.round(3)
    image2 = np.array(
        [[9.696, 6.044, 4.967], [7.814, 5.316, 2.866], [1.663, 4.916, 4.576]]
    )
    assert np.array_equal(image, image2)


def test_get_metadata_json():
    meta = maldi_ms.get_metadata_json()
    assert meta[6:27] == '"file_description": {'


def test_get_metadata():
    meta = maldi_ms.get_metadata()
    assert meta["pixel size x"] == 100.0


def _fresh():
    return reader_function(FILENAME)


def test_normalize_matches_hand_computed():
    ms = _fresh()
    raw = np.copy(ms.spectra[0][1])
    nz = raw[raw != 0.0]
    expected = {
        "tic": np.mean(nz),
        "rms": np.sqrt(np.mean(nz**2)),
        "median": np.median(nz),
    }
    for norm, divisor in expected.items():
        ms.normalize(norm)
        assert np.allclose(ms.new_spectra[0][1], raw / divisor)
        assert ms.n_unnormalizable == 0


def test_normalize_all_zero_spectrum_is_not_nan():
    for norm in ("tic", "rms", "median"):
        ms = _fresh()
        ms.spectra[0][1] = np.zeros_like(ms.spectra[0][1])
        with pytest.warns(RuntimeWarning, match="no usable signal"):
            ms.normalize(norm)
        out = ms.new_spectra[0][1]
        assert np.all(np.isfinite(out)) and not out.any()
        assert ms.n_unnormalizable == 1
        # other spectra are still normalized
        assert np.all(np.isfinite(ms.new_spectra[1][1]))
        assert ms.new_spectra[1][1].any()
