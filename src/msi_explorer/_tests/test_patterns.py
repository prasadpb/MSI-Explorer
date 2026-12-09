"""Pattern descriptors, classes and co-localization on simulated images."""
import numpy as np
import pytest

from msi_explorer import _patterns as pt

NY, NX = 40, 60
YY, XX = np.mgrid[:NY, :NX]
MASK = np.ones((NY, NX), dtype=bool)


def noisy(img, seed=0, rel=0.05):
    rng = np.random.RandomState(seed)
    return np.clip(img + rel * img.max() * rng.rand(*img.shape), 0, None)


def blob(cy, cx, sigma):
    return np.exp(-((YY - cy) ** 2 + (XX - cx) ** 2) / (2 * sigma ** 2))


def klass(img, mask=MASK, labels=None, thresholds=None):
    prep = pt.prepare_images(img[None], mask)[0]
    d = pt.descriptors(prep, mask, labels)
    return pt.classify(d, thresholds)[0], d


def test_morans_i_checkerboard_and_ramp():
    cb = ((YY + XX) % 2).astype(float)
    assert pt.morans_i(cb, MASK) == pytest.approx(-1.0, abs=0.03)
    assert pt.morans_i(XX.astype(float), MASK) > 0.95
    rng = np.random.RandomState(0)
    assert abs(pt.morans_i(rng.rand(NY, NX), MASK)) < 0.1


def test_plane_fit_perfect_ramp_and_direction():
    r2, angle, resid = pt.plane_fit(2.0 * XX + 1.0, MASK)
    assert r2 == pytest.approx(1.0) and angle == pytest.approx(0.0, abs=1e-6)
    assert np.abs(resid).max() < 1e-9
    _, angle_down, _ = pt.plane_fit(YY.astype(float), MASK)
    assert angle_down == pytest.approx(90.0, abs=1e-6)


def test_gini_extremes():
    assert pt.gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)
    one = np.zeros(100)
    one[0] = 1
    assert pt.gini(one) == pytest.approx(0.99, abs=1e-9)


def test_classes_on_simulated_patterns():
    assert klass(noisy(blob(20, 30, 2.5)))[0] == "hot-spot"
    assert klass(noisy(XX.astype(float) + 5))[0] == "gradient"
    d = pt.distance_to_boundary(MASK)
    assert klass(noisy(d ** 2))[0] == "central"
    assert klass(noisy(1.0 - d))[0] == "peripheral"
    assert klass(noisy(np.ones((NY, NX)), rel=0.2))[0] == \
        "diffuse / ubiquitous"
    rng = np.random.RandomState(1)
    sp = (rng.rand(NY, NX) < 0.15) * rng.gamma(2, 100, (NY, NX))
    assert klass(sp)[0] == "noise-like"
    few = np.zeros((NY, NX))
    few[3, 3] = few[10, 10] = 5.0
    assert klass(few)[0] == "sparse / insufficient signal"


def test_segment_specific_and_best_segment():
    labels = np.zeros((NY, NX), dtype=int)
    labels[:, :20], labels[:, 20:40], labels[:, 40:] = 1, 2, 3
    img = noisy(((XX >= 20) & (XX < 40)).astype(float))
    cls, d = klass(img, labels=labels)
    assert d["best_segment"] == 2 and d["segment_auc"] > 0.95
    assert d["segment_share"] > 0.9
    assert cls == "segment-specific"
    # with the default priority a plain band is not mistaken for a gradient
    assert d["plane_r2"] < 0.6


def test_mask_is_respected():
    mask = np.zeros((NY, NX), dtype=bool)
    mask[:, :30] = True
    a = noisy(blob(20, 10, 3))
    b = a.copy()
    b[:, 30:] = 1e6  # outside the mask: must not matter
    da = pt.descriptors(pt.prepare_images(a[None], mask)[0], mask)
    db = pt.descriptors(pt.prepare_images(b[None], mask)[0], mask)
    assert da == db
    assert da["n_mask"] == int(mask.sum())


def test_margin_and_thresholds_recorded():
    img = noisy(XX.astype(float) + 5)
    cls, d = klass(img)
    strict, _ = pt.classify(d, {"gradient_r2": 0.999999})[0], None
    assert cls == "gradient" and strict != "gradient"
    _, margin = pt.classify(d)
    assert margin is not None and margin >= 0
    res = pt.analyze(img[None].repeat(3, 0), ["a", "b", "c"], [1, 2, 3],
                     MASK, thresholds={"gradient_r2": 0.7})
    assert res.metadata["thresholds"]["gradient_r2"] == 0.7
    assert sum(res.metadata["pattern_counts"].values()) == 3


def test_colocalization_pairs():
    base = noisy(blob(15, 20, 6) + blob(30, 45, 4), 0)
    other = noisy(blob(15, 20, 6) + blob(30, 45, 4), 1)
    anti = noisy(blob(30, 10, 5), 2)
    imgs = pt.prepare_images(np.stack([base, other, anti, 3 * base]), MASK)
    corr, n_used, trend = pt.colocalization(imgs, MASK)
    assert np.allclose(corr, corr.T, equal_nan=True)
    assert np.allclose(np.diag(corr), 1.0)
    assert corr[0, 1] > 0.9 and corr[0, 3] == pytest.approx(1.0)
    assert corr[0, 2] < 0.1
    assert n_used[0, 0] == (imgs[0] > 0).sum()
    top = pt.top_colocalized(0, corr, list("abcd"), trend, n=2, n_used=n_used)
    assert [t["name"] for t in top][0] in ("d", "b") and len(top) == 2


def test_pairwise_exclusion_of_joint_zeros_matches_direct():
    rng = np.random.RandomState(3)
    a = (rng.rand(NY, NX) < 0.2) * rng.gamma(2, 10, (NY, NX))
    b = a * 0.5 + (rng.rand(NY, NX) < 0.1) * rng.gamma(2, 5, (NY, NX))
    corr, n_used, _ = pt.colocalization(np.stack([a, b]), MASK)
    union = (a > 0) | (b > 0)
    assert n_used[0, 1] == union.sum()
    assert corr[0, 1] == pytest.approx(np.corrcoef(a[union], b[union])[0, 1])


def test_trend_corrected_drops_for_shared_gradient_only():
    rng = np.random.RandomState(4)
    ramp = XX / XX.max() * 10
    a = ramp + rng.rand(NY, NX)
    b = ramp + rng.rand(NY, NX)
    corr, _, trend = pt.colocalization(np.stack([a, b]), MASK)
    assert corr[0, 1] > 0.9 and abs(trend[0, 1]) < 0.2


def test_spearman_runs_and_is_monotone_invariant():
    a = noisy(blob(15, 20, 6))
    imgs = pt.prepare_images(np.stack([a, a ** 2, noisy(blob(30, 45, 4), 2)]),
                             MASK)
    corr, n_used, _ = pt.colocalization(imgs, MASK, "spearman")
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-9)
    assert (n_used == MASK.sum()).all()


def test_grouping_recovers_two_families_and_is_deterministic():
    fam1 = [noisy(blob(12, 15, 5) + blob(28, 20, 4), s) for s in range(4)]
    fam2 = [noisy(blob(30, 48, 6), 10 + s) for s in range(4)]
    imgs = pt.prepare_images(np.stack(fam1 + fam2), MASK)
    g, k = pt.group_images(imgs, MASK, method="correlation", k=2)
    assert k == 2 and len(set(g[:4])) == 1 and len(set(g[4:])) == 1
    assert g[0] != g[4]
    g2, _ = pt.group_images(imgs, MASK, method="correlation", k=2)
    assert np.array_equal(g, g2)
    auto, kk = pt.group_images(imgs, MASK, method="correlation")
    assert kk == 2
    descs = [pt.descriptors(i, MASK) for i in imgs]
    gd, _ = pt.group_images(imgs, MASK, descs, "descriptor", k=2, seed=1)
    assert gd.min() >= 1


def test_zero_variance_images_are_ungrouped_not_dropped():
    imgs = np.stack([noisy(blob(12, 15, 5)), noisy(blob(30, 40, 5), 1),
                     noisy(blob(20, 30, 8), 2), np.zeros((NY, NX))])
    res = pt.analyze(imgs, list("abcd"), [1, 2, 3, 4], MASK, k=2)
    assert len(res.rows) == 4
    assert res.rows[3]["group"] == 0 and res.rows[3]["pattern"].startswith("sparse")
    assert res.metadata["n_ungrouped"] >= 1


def test_tissue_mask_and_validation():
    coords = [(1, 1, 1), (2, 1, 1), (2, 2, 1)]
    m = pt.tissue_mask(coords, (3, 3))
    assert m.sum() == 3 and m[0, 0] and m[0, 1] and m[1, 1]
    labels = np.zeros((3, 3), dtype=int)
    labels[0, 0] = 1
    assert pt.tissue_mask(coords, (3, 3), labels).sum() == 1
    with pytest.raises(ValueError):
        pt.analyze(np.zeros((2, 3, 3)), ["a", "b"], None, m)
