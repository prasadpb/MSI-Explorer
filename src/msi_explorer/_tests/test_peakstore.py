"""PeakStore fast paths must equal the list-based reference implementations."""
import numpy as np
import pytest

from msi_explorer._mean_spectrum import mean_spectrum
from msi_explorer._peakstore import PeakStore, window_sums
from msi_explorer._segmentation import bin_spectra, make_bins
from msi_explorer._targeted import batch_ion_images


def processed(n=40, dtype=np.float64, seed=0, empty=(3,)):
    rng = np.random.default_rng(seed)
    spectra = []
    for i in range(n):
        k = 0 if i in empty else int(rng.integers(20, 200))
        mz = np.sort(rng.uniform(100, 400, k)).astype(dtype)
        spectra.append([mz, rng.gamma(2.0, 5.0, k).astype(dtype)])
        if k:
            spectra[-1][1][rng.random(k) < 0.1] = 0.0
    return spectra


def continuous(n=30, dtype=np.float64, seed=1):
    rng = np.random.default_rng(seed)
    axis = np.linspace(100, 400, 500).astype(dtype)
    spectra = []
    for _ in range(n):
        inten = rng.gamma(2.0, 5.0, 500).astype(dtype)
        inten[rng.random(500) < 0.6] = 0.0
        spectra.append([axis, inten])
    return spectra


def coords(n):
    nx = 7
    return [(i % nx + 1, i // nx + 1, 1) for i in range(n)]


DATA = [("processed64", lambda: processed()),
        ("processed32", lambda: processed(dtype=np.float32)),
        ("continuous64", lambda: continuous()),
        ("continuous32", lambda: continuous(dtype=np.float32))]


@pytest.mark.parametrize("name,make", DATA)
def test_list_interface_and_layout(name, make):
    sp = make()
    st = PeakStore.from_spectra(sp)
    assert len(st) == len(sp) and st.is_sorted
    for i in (0, 3, len(sp) - 1, -1):
        np.testing.assert_array_equal(st[i][0], sp[i][0])
        np.testing.assert_array_equal(st[i][1], sp[i][1])
    assert st.shared_axis == name.startswith("continuous")
    assert st.mz.dtype == sp[0][0].dtype


@pytest.mark.parametrize("name,make", DATA)
@pytest.mark.parametrize("unit,tol", [("Da", 0.05), ("ppm", 20.0)])
def test_targeted_images_equal_reference(name, make, unit, tol):
    sp = make()
    st = PeakStore.from_spectra(sp)
    targets = np.array([100.0, 150.3, 222.2, 399.9, 450.0, 50.0])
    ref = batch_ion_images(sp, coords(len(sp)), targets, tol, unit)
    fast = batch_ion_images(st, coords(len(sp)), targets, tol, unit)
    np.testing.assert_allclose(fast, ref, rtol=1e-9, atol=1e-9)
    assert fast.shape == ref.shape


def test_window_edges_are_inclusive_and_outside_is_zero():
    mz = np.array([10.0, 20.0, 30.0])
    st = PeakStore.from_spectra([[mz, np.array([1.0, 2.0, 4.0])]])
    s = window_sums(st, [20.0, 5.0, 31.0, 10.0], [30.0, 6.0, 40.0, 10.0])
    assert s[:, 0].tolist() == [6.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("name,make", DATA)
def test_binning_equals_reference(name, make):
    sp = make()
    st = PeakStore.from_spectra(sp)
    edges = make_bins(100.0, 400.0, 0.1)
    ref = bin_spectra(sp, edges)
    fast = bin_spectra(st, edges)
    assert fast.shape == ref.shape
    np.testing.assert_allclose(fast.toarray(), ref.toarray(), rtol=1e-9,
                               atol=1e-12)


@pytest.mark.parametrize("make", [processed, continuous])
@pytest.mark.parametrize("indices", [None, [2, 5, 6, 9, 29]])
def test_mean_spectrum_equals_reference_float64(make, indices):
    sp = make()
    st = PeakStore.from_spectra(sp)
    mz_r, m_r, n_r = mean_spectrum(sp, indices)
    mz_f, m_f, n_f = mean_spectrum(st, indices)
    assert n_r == n_f
    np.testing.assert_allclose(mz_f, mz_r, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m_f, m_r, rtol=1e-9, atol=1e-12)


def test_mean_spectrum_float32_conserves_total_intensity():
    sp = processed(dtype=np.float32)
    st = PeakStore.from_spectra(sp)
    mz_f, m_f, n = mean_spectrum(st)
    total = sum(float(np.sum(s[1], dtype=np.float64)) for s in sp)
    assert np.isclose(m_f.sum() * n, total, rtol=1e-6)


def test_empty_roi_and_unsorted_fallback():
    st = PeakStore.from_spectra(processed())
    with pytest.raises(ValueError):
        mean_spectrum(st, [])
    bad = [[np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])]]
    st = PeakStore.from_spectra(bad)
    assert not st.is_sorted
    # fast paths are skipped for unsorted data -> reference result
    edges = np.array([0.0, 1.5, 4.0])
    assert bin_spectra(st, edges).toarray().tolist() == [[1.0, 2.0]]


def test_mean_spectrum_unsorted_key_range_fallback():
    """mean_spectrum's own fast path (not just bin_spectra's) must fall
    back correctly when m/z is not sorted within a spectrum -- this
    exercises the compiled full-scan min/max, not the sorted first/last
    shortcut."""
    bad = [[np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])],
           [np.array([]), np.array([])],
           [np.array([4.0, 0.5]), np.array([2.0, 2.0])]]
    st = PeakStore.from_spectra(bad)
    assert not st.is_sorted
    mz_r, m_r, n_r = mean_spectrum(bad)
    mz_f, m_f, n_f = mean_spectrum(st)
    assert n_r == n_f
    np.testing.assert_allclose(mz_f, mz_r, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m_f, m_r, rtol=1e-9, atol=1e-12)


def test_with_intensities_keeps_layout():
    st = PeakStore.from_spectra(processed())
    new = st.with_intensities(st.inten * 2)
    np.testing.assert_allclose(new[1][1], st[1][1] * 2)
    with pytest.raises(ValueError):
        st.with_intensities(st.inten[:-1])


@pytest.mark.parametrize("name,make", DATA)
def test_slices_are_views_and_chunked_targeted_extraction_matches(name, make):
    """Regression: the targeted-ion worker slices the store in chunks
    (``spectra[a:b]``), which used to raise "int() argument ... 'slice'"."""
    sp = make()
    st = PeakStore.from_spectra(sp)
    cc = coords(len(sp))
    part = st[5:12]
    assert isinstance(part, PeakStore) and len(part) == 7
    for k in range(7):
        np.testing.assert_array_equal(part[k][1], sp[5 + k][1])
    assert len(st[::3]) == len(sp[::3]) and len(st[len(sp):]) == 0
    assert part.mz is st.mz                      # view, no copy
    targets, shape = [150.0, 222.2, 333.3], (len(sp) // 7 + 1, 7)
    whole = batch_ion_images(st, cc, targets, 0.5, "Da", shape=shape)
    chunked = np.zeros_like(whole)
    for a in range(0, len(st), 8):               # as in _targeted_window
        b = min(a + 8, len(st))
        chunked += batch_ion_images(st[a:b], cc[a:b], targets, 0.5, "Da",
                                    shape=shape)
    np.testing.assert_allclose(chunked, whole)
    ref = batch_ion_images(sp, cc, targets, 0.5, "Da", shape=shape)
    np.testing.assert_allclose(chunked, ref)
