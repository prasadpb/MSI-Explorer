"""Headless tests for the per-pixel mean spectrum."""
import numpy as np
import pytest

from msi_explorer._mean_spectrum import mean_spectrum


def _processed():
    # pixel 0 and 1 share m/z 100.0; 200.0 only in pixel 0; 300.0 only in 2
    return [
        [np.array([100.0, 200.0]), np.array([4.0, 2.0])],
        [np.array([100.00004, 150.0]), np.array([2.0, 6.0])],
        [np.array([300.0]), np.array([9.0])],
    ]


def test_shared_axis_equals_numpy_mean_and_keeps_mz():
    mz = np.linspace(100.0, 101.0, 11)
    rng = np.random.default_rng(0)
    inten = rng.random((5, 11))
    spectra = [[mz.copy(), row] for row in inten]
    out_mz, mean, n = mean_spectrum(spectra)
    assert n == 5
    assert np.array_equal(out_mz, mz)
    assert np.allclose(mean, inten.mean(axis=0))


def test_processed_mode_is_sum_over_all_pixels_divided_by_n():
    mz, mean, n = mean_spectrum(_processed())
    assert n == 3
    result = dict(zip(np.round(mz, 4), mean))
    # 100.0 and 100.00004 round to the same bin: (4 + 2) / 3 pixels
    assert result[100.0] == pytest.approx(2.0)
    assert result[150.0] == pytest.approx(2.0)   # 6 / 3
    assert result[200.0] == pytest.approx(2.0 / 3)
    assert result[300.0] == pytest.approx(3.0)   # 9 / 3, others count as 0
    assert len(mz) == 4 and np.all(np.diff(mz) > 0)


def test_indices_subset_uses_only_those_pixels():
    mz, mean, n = mean_spectrum(_processed(), indices=[0, 1])
    assert n == 2
    result = dict(zip(np.round(mz, 4), mean))
    assert result[100.0] == pytest.approx(3.0)   # (4 + 2) / 2
    assert 300.0 not in result


def test_chunk_size_does_not_change_result():
    a = mean_spectrum(_processed(), chunk=1)
    b = mean_spectrum(_processed(), chunk=256)
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])


def test_empty_selection_raises():
    with pytest.raises(ValueError, match="empty"):
        mean_spectrum(_processed(), indices=[])


def test_example_file_total_matches_sum_divided_by_pixels():
    from msi_explorer import napari_get_reader

    f = "src/msi_explorer/_tests/data/Example_Processed.imzML"
    ms = napari_get_reader(f)(f)
    spectra = ms.get_all_spectra()
    mz, mean, n = mean_spectrum(spectra)
    assert n == 9
    total = sum(float(np.sum(s[1])) for s in spectra)
    assert float(mean.sum()) == pytest.approx(total / 9)


def test_whole_dataset_mean_is_memoised_and_invalidated(tmp_path):
    import numpy as np
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer._mean_spectrum import mean_spectrum
    from .llm_fixtures import write_dataset

    ms = Maldi_MS(write_dataset(tmp_path / "m.imzML", nx=8, ny=6))
    st = ms.get_all_spectra()
    mz1, m1, n1 = mean_spectrum(st)
    assert st._mean_cache[1][2] == n1
    m1[:] = -1                                   # caller mutation is harmless
    mz2, m2, _ = mean_spectrum(st)
    assert m2.max() > 0
    st.inten[:] = st.inten * 2                   # in-place change: new result
    _, m3, _ = mean_spectrum(st)
    assert np.allclose(m3, 2 * m2)
