"""Fast loader / vectorised processing equal the original per-spectrum code."""
import numpy as np
import pytest
from pyimzml.ImzMLParser import ImzMLParser, getionimage
from pyimzml.ImzMLWriter import ImzMLWriter

from msi_explorer._maldi_ms_data import Maldi_MS


def write(path, mode, dtype, n=24, points=300, seed=3, empty=()):
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype).type
    axis = np.linspace(100, 500, points)
    with ImzMLWriter(str(path), mz_dtype=dt, intensity_dtype=dt, mode=mode,
                     spec_type="centroid") as w:
        for i in range(n):
            xy = (i % 6 + 1, i // 6 + 1, 1)
            if mode == "continuous":
                inten = rng.gamma(2.0, 20.0, points) * (rng.random(points)
                                                         < 0.5)
                if i in empty:
                    inten[:] = 0
                w.addSpectrum(axis, inten, xy)
            else:
                k = 1 if i in empty else int(rng.integers(40, points))
                inten = rng.gamma(2.0, 20.0, k)
                if i in empty:          # no usable signal
                    inten[:] = 0
                w.addSpectrum(np.sort(rng.uniform(100, 500, k)), inten, xy)
    return str(path)


CASES = [("processed", "float32"), ("processed", "float64"),
         ("continuous", "float32"), ("continuous", "float64")]


@pytest.fixture(params=CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def ms_and_file(request, tmp_path):
    mode, dtype = request.param
    f = write(tmp_path / "t.imzML", mode, dtype, empty=(2,))
    return Maldi_MS(f), f


def test_loader_equals_pyimzml(ms_and_file):
    ms, f = ms_and_file
    p = ImzMLParser(f)
    assert len(ms.spectra) == len(p.coordinates)
    for i in range(len(p.coordinates)):
        mz, inten = p.getspectrum(i)
        np.testing.assert_array_equal(ms.spectra[i][0], mz)
        np.testing.assert_array_equal(ms.spectra[i][1], inten)
    assert ms.spectra.shared_axis == (ms.spectra.mz.size
                                      == ms.spectra.length[0])


@pytest.mark.parametrize("mz,tol", [(250.0, 0.5), (301.3, 0.05), (480.0, 2.0)])
def test_ion_image_equals_pyimzml(ms_and_file, mz, tol):
    ms, f = ms_and_file
    ref = getionimage(ImzMLParser(f), mz, tol)
    np.testing.assert_allclose(ms.get_ion_image(mz, tol), ref, rtol=1e-6)


def _ref_norm(inten, mz, kind, mz0=300.0, tol=5.0):
    inten = inten.astype(np.float64)
    nz = inten[inten != 0]
    if kind == "peak":
        sel = inten[(mz >= mz0 - tol) & (mz <= mz0 + tol)]
        m = sel.max() if sel.size else 0.0
        return inten * (100.0 / m if m > 0 else 0.0)
    if nz.size == 0:
        return np.zeros_like(inten)
    d = {"tic": nz.mean(), "rms": np.sqrt(np.mean(nz ** 2)),
         "median": np.median(nz)}[kind]
    return inten / d


@pytest.mark.parametrize("kind", ["tic", "rms", "median", "peak"])
def test_normalization_equals_reference(ms_and_file, kind):
    ms, _ = ms_and_file
    with pytest.warns(RuntimeWarning) if kind != "peak" else _nullcontext():
        ms.normalize(kind, 300.0, 5.0)
    assert ms.is_norm
    for i in range(len(ms.spectra)):
        mz, raw = ms.spectra[i]
        np.testing.assert_allclose(ms.new_spectra[i][1],
                                   _ref_norm(raw, mz, kind), rtol=2e-6,
                                   atol=1e-6)
    assert ms.n_unnormalizable == (0 if kind == "peak" else 1)
    # the ion image now reflects the normalized spectra
    ref = np.zeros_like(ms.get_ion_image(300.0, 5.0))
    for i, (x, y, _) in enumerate(ms.coordinates):
        mz, v = ms.new_spectra[i]
        ref[y - 1, x - 1] = v[(mz >= 295) & (mz <= 305)].sum()
    np.testing.assert_allclose(ms.get_ion_image(300.0, 5.0), ref, rtol=1e-5,
                               atol=1e-6)


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_noise_and_hotspot_match_reference_and_do_not_accumulate(ms_and_file):
    ms, _ = ms_and_file
    raw = ms.spectra.inten.copy()
    nz = raw[raw != 0]
    limit = np.percentile(nz, 5.0)
    ms.noise_reduction(5.0)
    expect = np.where((raw != 0) & (raw < limit), 0, raw)
    np.testing.assert_array_equal(ms.new_spectra.inten, expect)
    first = ms.new_spectra.inten.copy()
    ms.noise_reduction(5.0)                    # repeating changes nothing
    np.testing.assert_array_equal(ms.new_spectra.inten, first)
    np.testing.assert_array_equal(ms.spectra.inten, raw)   # data untouched

    ms.normalize("original")                   # keeps the denoised data
    assert not ms.is_norm
    ms.remove_hotspots(95.0)
    cap = np.percentile(first[first != 0], 95.0)
    np.testing.assert_array_equal(ms.new_spectra.inten,
                                  np.where(first > cap, cap, first))
    ms.reset_preprocessing()
    np.testing.assert_array_equal(ms.get_all_spectra().inten, raw)


def test_normalize_starts_from_denoised_data(ms_and_file):
    ms, _ = ms_and_file
    ms.noise_reduction(10.0)
    denoised = ms.new_spectra.inten.copy()
    ms.normalize("rms")
    for i in (0, 5):
        s, e = ms.spectra.int_start[i], ms.spectra.int_start[i] + \
            ms.spectra.length[i]
        d = denoised[s:e].astype(np.float64)
        nz = d[d != 0]
        np.testing.assert_allclose(ms.new_spectra[i][1],
                                   d / np.sqrt(np.mean(nz ** 2)), rtol=2e-6)


def test_centroiding_replaces_acquired_data(tmp_path):
    # profile-like Gaussians on a continuous axis
    axis = np.linspace(100, 200, 2000)
    with ImzMLWriter(str(tmp_path / "p.imzML"), mz_dtype=np.float64,
                     intensity_dtype=np.float32, mode="continuous",
                     spec_type="profile") as w:
        for i in range(4):
            y = 50 * np.exp(-0.5 * ((axis - 150) / 0.5) ** 2)
            y[y < 0.5] = 0
            w.addSpectrum(axis, y, (i + 1, 1, 1))
    ms = Maldi_MS(str(tmp_path / "p.imzML"))
    assert not ms.check_centroid()
    ms.centroid_data()
    assert ms.is_centroid and ms.check_centroid()
    mz, inten = ms.get_spectrum(0)
    assert len(mz) == 1 and abs(mz[0] - 150) < 0.01
    ms.normalize("tic")                       # works on the centroids
    assert len(ms.get_spectrum(0)[0]) == 1
