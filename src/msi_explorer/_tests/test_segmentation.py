"""Segmentation on simulated data with known regions (no GUI, no network)."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from msi_explorer import _segmentation as seg  # noqa: E402

NY, NX = 18, 30
MZ_PEAKS = {1: [150.0, 250.0], 2: [350.0, 450.0], 3: [550.0, 650.0]}


def region_map():
    truth = np.ones((NY, NX), dtype=int)
    truth[:, 10:20] = 2
    truth[:, 20:] = 3
    return truth


def simulate(seed=0, holes=(), empty=()):
    """Three vertical bands, each with two region-specific peaks."""
    rng = np.random.RandomState(seed)
    truth = region_map()
    spectra, coords = [], []
    for y in range(NY):
        for x in range(NX):
            if (y, x) in holes:
                continue
            peaks = MZ_PEAKS[truth[y, x]]
            mz = np.array(sorted(peaks + [200.0, 300.0]))  # shared matrix
            inten = np.array([
                (1000.0 if m in peaks else 300.0) * rng.uniform(0.7, 1.3)
                for m in mz
            ])
            if (y, x) in empty:
                mz, inten = np.array([]), np.array([])
            spectra.append([mz, inten])
            coords.append((x + 1, y + 1, 1))
    return spectra, coords, truth


def agreement(labels, truth):
    """Best-permutation pixel agreement (3 classes)."""
    from itertools import permutations

    best = 0.0
    for perm in permutations([1, 2, 3]):
        mapped = np.zeros_like(labels)
        for src, dst in zip((1, 2, 3), perm):
            mapped[labels == src] = dst
        best = max(best, float((mapped == truth).mean()))
    return best


def test_bins_and_binning_hand_computed():
    edges = seg.make_bins(100.0, 110.0, 1.0)
    assert len(edges) == 11
    B = seg.bin_spectra(
        [[np.array([100.2, 100.8, 105.0, 111.0]),
          np.array([1.0, 2.0, 4.0, 8.0])]], edges)
    dense = B.toarray()[0]
    assert dense[0] == 3.0 and dense[5] == 4.0 and dense.sum() == 7.0
    ppm = seg.make_bins(100.0, 200.0, 10.0, "ppm")
    assert np.allclose(ppm[1] / ppm[0], 1 + 10e-6)
    assert ppm[-1] >= 200.0


@pytest.mark.parametrize("method", seg.METHODS)
def test_methods_recover_known_regions(method):
    spectra, coords, truth = simulate()
    res = seg.segment(spectra, coords, method=method, k=3,
                      mz_range=(100.0, 700.0), bin_width=1.0, seed=1)
    assert res.labels.shape == (NY, NX)
    assert set(np.unique(res.labels)) == {1, 2, 3}
    assert agreement(res.labels, truth) > 0.97
    assert res.metadata["method"] == method
    assert res.metadata["normalization"] == "tic"
    assert res.metadata["n_pixels_used"] == NY * NX


@pytest.mark.parametrize("method", seg.METHODS)
def test_deterministic_for_seed(method):
    spectra, coords, _ = simulate()
    kw = dict(method=method, k=3, mz_range=(100.0, 700.0), bin_width=1.0,
              seed=5)
    a = seg.segment(spectra, coords, **kw).labels
    b = seg.segment(spectra, coords, **kw).labels
    assert np.array_equal(a, b)


def test_missing_and_empty_pixels_are_background_and_counted():
    holes = {(0, 0), (0, 1)}      # no spectrum acquired
    empty = {(5, 5), (6, 6)}      # spectrum without peaks
    spectra, coords, _ = simulate(holes=holes, empty=empty)
    res = seg.segment(spectra, coords, method="spatial_ward", k=3,
                      mz_range=(100.0, 700.0), bin_width=1.0)
    assert res.labels[0, 0] == 0 and res.labels[0, 1] == 0
    assert res.labels[5, 5] == 0 and res.labels[6, 6] == 0
    assert res.metadata["n_pixels_excluded_no_signal"] == 2
    assert res.metadata["n_pixels_total"] == NY * NX - 2
    assert (res.labels > 0).sum() == NY * NX - 4


def test_markers_point_to_region_specific_peaks():
    spectra, coords, truth = simulate()
    res = seg.segment(spectra, coords, method="pca_kmeans", k=3,
                      mz_range=(100.0, 700.0), bin_width=1.0, seed=0)
    for s in (1, 2, 3):
        rows = [m for m in res.markers if m["segment"] == s]
        region = np.bincount(truth[res.labels == s]).argmax()
        top2 = rows[:2]  # ranked by log2 fold change
        assert len(top2) == 2
        for m in top2:  # bin centre = peak + 0.5 for 1 Da bins from 100
            assert min(abs(m["mz"] - 0.5 - p) for p in MZ_PEAKS[region]) < 1.0
            assert m["log2_fc"] > 1.0 and m["coverage_in"] >= 0.2
            assert m["coverage_out"] < m["coverage_in"]


def test_normalization_options_and_validation():
    spectra, coords, _ = simulate()
    for norm in ("tic", "l2", "none"):
        for tr in ("sqrt", "log1p", "none"):
            res = seg.segment(spectra, coords, k=3, mz_range=(100, 700),
                              bin_width=1.0, normalization=norm,
                              transform=tr)
            assert res.metadata["transform"] == tr
    with pytest.raises(ValueError):
        seg.build_features(spectra, (100, 700), normalization="bogus")
    with pytest.raises(ValueError):
        seg.build_features(spectra, (1000, 2000), bin_width=1.0)  # no signal


def test_scan_k_prefers_true_k_for_kmeans():
    spectra, coords, _ = simulate()
    scores = dict(seg.scan_k(spectra, coords, ks=range(2, 7),
                             mz_range=(100, 700), bin_width=1.0))
    assert max(scores, key=scores.get) == 3


def test_grid_connectivity_neighbours():
    rows = np.array([0, 0, 1, 5])
    cols = np.array([0, 1, 1, 5])
    c4 = seg.grid_connectivity(rows, cols, (6, 6), eight=False)
    c8 = seg.grid_connectivity(rows, cols, (6, 6), eight=True)
    assert c4.nnz == 4 and c8.nnz == 6       # (0,0)-(1,1) only with 8
    assert (c8 != c8.T).nnz == 0


def test_segment_markers_match_dense_reference():
    import numpy as np
    from scipy import sparse
    from types import SimpleNamespace
    from msi_explorer._segmentation import segment_markers

    rng = np.random.default_rng(1)
    dense = rng.gamma(1, 1, (60, 25)) * (rng.random((60, 25)) < 0.6)
    labels = rng.integers(0, 4, 60)               # includes label 0
    feat = SimpleNamespace(X=sparse.csc_matrix(dense),
                           mz=np.linspace(100, 200, 25))
    rows = segment_markers(feat, labels, top_n=25, min_coverage=0.0)
    eps = 1e-3 * dense[dense > 0].mean()
    for r in rows:
        ins = labels == r["segment"]
        j = int(np.argmin(abs(feat.mz - r["mz"])))
        mi, mo = dense[ins, j].mean(), dense[~ins, j].mean()
        assert np.isclose(r["mean_in"], mi) and np.isclose(r["mean_out"], mo)
        assert np.isclose(r["log2_fc"], np.log2((mi + eps) / (mo + eps)))
        assert np.isclose(r["coverage_in"], (dense[ins, j] > 0).mean())
        assert np.isclose(r["coverage_out"], (dense[~ins, j] > 0).mean())
    assert {r["segment"] for r in rows} == {1, 2, 3}
