"""Per-pixel mass error map: recovers a known drift in profile data."""
import numpy as np

from msi_explorer._peakstore import PeakStore
from msi_explorer._targeted import mass_error_map

TARGET = 200.0


def _store(nx=30, ny=10, drift_ppm_per_px=0.1, seed=0):
    rng = np.random.default_rng(seed)
    axis = np.linspace(199.99, 200.01, 400)        # 50 ppm half range
    mzs, ints = [], []
    for y in range(ny):
        for x in range(nx):
            true = TARGET * (1 + (-1.5 + drift_ppm_per_px * x) * 1e-6)
            amp = 1000.0 * (0.5 + rng.random())
            sig = 200.0 * 3e-6 / 2.355                # FWHM 3 ppm
            inten = amp * np.exp(-0.5 * ((axis - true) / sig) ** 2)
            inten += rng.random(axis.size) * 2
            mzs.append(axis.copy())
            ints.append(inten.astype(np.float32))
    coords = [(x + 1, y + 1, 1) for y in range(ny) for x in range(nx)]
    return PeakStore.from_spectra([[m, i] for m, i in zip(mzs, ints)]), \
        coords, (ny, nx)


def test_recovers_known_drift_and_trend():
    store, coords, shape = _store()
    res = mass_error_map(store, coords, TARGET, search_ppm=10, shape=shape)
    s = res["summary"]
    expected = -1.5 + 0.1 * np.arange(30)
    got = np.nanmedian(res["ppm"], axis=0)
    ok = np.abs(expected) < 6                        # inside the window
    assert np.nanmax(np.abs(got[ok] - expected[ok])) < 0.3
    assert abs(s["trend_ppm_per_100px_x"] - 10.0) < 1.5
    assert abs(s["trend_ppm_per_100px_y"]) < 1.0
    assert s["n_used"] > 0.5 * s["n_pixels"]


def test_python_fallback_equals_numba_kernel():
    store, coords, shape = _store(nx=12, ny=4)
    a = mass_error_map(store, coords, TARGET, 10, shape)
    b = mass_error_map(store.to_list(), coords, TARGET, 10, shape)
    assert np.allclose(a["ppm"], b["ppm"], equal_nan=True)
    assert a["summary"]["n_used"] == b["summary"]["n_used"]


def test_peaks_outside_window_are_excluded_not_biased():
    store, coords, shape = _store(drift_ppm_per_px=0.5)   # up to +13 ppm
    res = mass_error_map(store, coords, TARGET, search_ppm=10, shape=shape)
    s = res["summary"]
    assert s["n_excluded_truncated_at_window_edge"] > 0
    used = res["ppm"][np.isfinite(res["ppm"])]
    assert used.max() < 10.5            # nothing clipped to the edge reported
