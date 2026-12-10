"""Landmark registration on synthetic data with known ground truth."""
import numpy as np
import pytest

from msi_explorer import _registration as rg

NY, NX = 60, 90          # MSI grid
H, W = 300, 450          # optical image, 5x finer


def make_T(angle=17.0, sx=0.2, sy=0.2, shear=0.0, tx=5.0, ty=-3.0,
           mirror=False):
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    L = R @ np.array([[sx, shear * sy], [0, sy]])
    if mirror:
        L = L @ np.diag([-1.0, 1.0])
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = L, [tx, ty]
    return T


def landmarks(T, n=8, noise=0.0, seed=0):
    rng = np.random.RandomState(seed)
    src = np.column_stack([rng.uniform(20, W - 20, n),
                           rng.uniform(20, H - 20, n)])
    return src, rg.apply_points(T, src) + noise * rng.randn(n, 2)


def test_affine_recovers_known_transform():
    T = make_T(angle=17, sx=0.21, sy=0.19, shear=0.05)
    src, dst = landmarks(T, noise=0.0)
    assert np.allclose(rg.fit_transform(src, dst, "affine"), T, atol=1e-9)
    src, dst = landmarks(T, n=12, noise=0.3, seed=1)
    fit = rg.fit_transform(src, dst, "affine")
    probe = np.array([[50.0, 50.0], [400.0, 250.0], [200.0, 150.0]])
    err = np.linalg.norm(rg.apply_points(fit, probe)
                         - rg.apply_points(T, probe), axis=1)
    assert err.max() < 0.5  # MSI pixels, with 0.3 px landmark noise


def test_similarity_recovers_and_reflection_needs_flag():
    T = make_T(angle=-30, sx=0.2, sy=0.2)
    src, dst = landmarks(T)
    assert np.allclose(rg.fit_transform(src, dst, "similarity"), T, atol=1e-9)
    Tm = make_T(angle=10, mirror=True)
    src, dst = landmarks(Tm)
    plain = rg.fit_transform(src, dst, "similarity")
    flipped = rg.fit_transform(src, dst, "similarity", allow_reflection=True)
    assert np.allclose(flipped, Tm, atol=1e-8)
    assert rg._sse(plain, src, dst) > 1.0  # a mirrored slide cannot be fit
    assert rg.decompose(flipped)["reflection"]
    assert not rg.decompose(plain)["reflection"]


def test_invalid_landmarks_rejected():
    T = make_T()
    src, dst = landmarks(T, n=2)
    with pytest.raises(ValueError, match="at least 3"):
        rg.fit_transform(src, dst, "affine")
    line = np.column_stack([np.arange(5) * 10.0, np.arange(5) * 5.0])
    with pytest.raises(ValueError, match="collinear"):
        rg.fit_transform(line, rg.apply_points(T, line), "affine")
    same = np.tile([[10.0, 10.0]], (4, 1))
    with pytest.raises(ValueError, match="same point"):
        rg.fit_transform(same, same, "similarity")
    with pytest.raises(ValueError):
        rg.fit_transform(src, dst[:1], "similarity")


def test_three_landmarks_have_zero_residual_and_loo_not_estimable():
    T = make_T()
    src, dst = landmarks(T, n=3, noise=0.5, seed=3)
    reg = rg.fit_registration(src, dst, "affine")
    assert reg.rmse_px < 1e-9
    assert reg.loo_rmse_px is None
    assert any("not estimable" in w for w in reg.warnings)


def test_loo_tre_exceeds_fit_residual_with_noise():
    T = make_T()
    src, dst = landmarks(T, n=8, noise=0.4, seed=5)
    reg = rg.fit_registration(src, dst, "affine", msi_shape=(NY, NX),
                              pixel_size_um=50.0)
    assert reg.loo_rmse_px is not None and reg.loo_rmse_px > reg.rmse_px
    assert 0.1 < reg.loo_rmse_px < 2.0
    assert len(reg.residuals_px) == len(reg.loo_errors_px) == 8


def test_warnings_for_shear_and_small_coverage():
    T = make_T(shear=0.4, sy=0.3)
    src, dst = landmarks(T, n=6)
    reg = rg.fit_registration(src, dst, "affine")
    assert any("shear" in w for w in reg.warnings)
    tight = np.array([[10.0, 10], [30, 12], [12, 32], [31, 33]])
    reg2 = rg.fit_registration(tight, rg.apply_points(make_T(), tight),
                               "affine", msi_shape=(NY, NX))
    assert any("span only" in w for w in reg2.warnings)


def test_to_napari_affine_matches_world_mapping():
    T = make_T(angle=25, sx=0.22, sy=0.18, tx=7, ty=4)
    f = 7
    A = rg.to_napari_affine(T, f)
    rng = np.random.RandomState(0)
    rc = np.column_stack([rng.uniform(0, H, 6), rng.uniform(0, W, 6)])  # (r, c)
    world = (A @ np.column_stack([rc, np.ones(6)]).T).T[:, :2]
    xy = rg.apply_points(T, rc[:, ::-1])             # MSI (x, y)
    expected = f * xy[:, ::-1] + (f - 1) / 2        # (row, col)
    assert np.allclose(world, expected)
    assert np.allclose(rg.to_napari_affine(np.eye(3), 1), np.eye(3))


def optical_scene(T):
    """Optical image with a bright disc, plus its exact MSI-grid truth."""
    yy, xx = np.mgrid[:H, :W]
    disc = ((xx - 250) ** 2 + (yy - 140) ** 2) < 60 ** 2
    return disc


def test_roi_maps_to_expected_msi_pixels():
    T = make_T(angle=17, sx=0.2, sy=0.2, tx=6, ty=2)
    disc = optical_scene(T)
    optical = disc.astype(np.int32)
    optical[: H // 2, : W // 4] = np.where(optical[: H // 2, : W // 4] == 0, 2, 1)
    labels, info = rg.roi_to_msi_mask(optical, T, (NY, NX))
    area_msi = disc.sum() * abs(np.linalg.det(T[:2, :2]))
    assert info["n_pixels"][1] == pytest.approx(area_msi, rel=0.06)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert info["n_partial"] > 0
    # centre of the disc maps inside the ROI
    cx, cy = rg.apply_points(T, [[250, 140]])[0]
    assert labels[int(round(cy)), int(round(cx))] == 1


def test_roi_valid_mask_and_erosion_are_counted():
    T = make_T(tx=6, ty=2)
    optical = optical_scene(T).astype(np.int32)
    full, info_full = rg.roi_to_msi_mask(optical, T, (NY, NX))
    valid = np.ones((NY, NX), dtype=bool)
    valid[:, : NX // 2] = False
    part, info = rg.roi_to_msi_mask(optical, T, (NY, NX), valid=valid)
    assert info["n_no_spectrum"] == int(((full > 0) & ~valid).sum()) > 0
    assert (part[~valid] == 0).all()
    er, info_er = rg.roi_to_msi_mask(optical, T, (NY, NX), erode_px=1)
    assert info_er["n_eroded"] > 0
    assert (er > 0).sum() == (full > 0).sum() - info_er["n_eroded"]
    strict, _ = rg.roi_to_msi_mask(optical, T, (NY, NX), min_coverage=0.99)
    assert (strict > 0).sum() < (full > 0).sum()


def test_warp_round_trip_labels_and_images():
    T = make_T(angle=12, sx=0.2, sy=0.2, tx=4, ty=3)
    msi = np.zeros((NY, NX), dtype=np.int32)
    msi[20:40, 30:60] = 3
    opt = rg.warp_to_optical(msi, T, (H, W), nearest=True)
    assert set(np.unique(opt)) == {0, 3} and opt.dtype == np.int32
    back = rg.warp_to_msi(opt, T, (NY, NX), nearest=True)
    assert (back == msi).mean() > 0.97
    img = np.random.RandomState(0).rand(NY, NX).astype(np.float32)
    up = rg.warp_to_optical(img, T, (H, W))
    assert up.shape == (H, W) and up.dtype == np.float32


def test_render_overlay_shapes_and_label_integrity():
    T = make_T(angle=5, sx=0.2, sy=0.2, tx=3, ty=3)
    optical = np.full((H, W, 3), 200, dtype=np.uint8)
    labels = np.zeros((NY, NX), dtype=np.int32)
    labels[10:30, 20:50] = 2
    rgb, warped = rg.render_overlay(optical, labels, T, "labels", alpha=1.0)
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
    assert set(np.unique(warped)) == {0, 2}
    painted = (rgb != 200).any(axis=-1)
    assert painted.sum() == (warped > 0).sum()
    assert (rgb[warped > 0] == rg.PALETTE[1]).all()
    ion = np.zeros((NY, NX))
    ion[10:30, 20:50] = np.linspace(1, 5, 30)[None, :]
    rgb2, w2 = rg.render_overlay(optical[..., 0], ion, T, "image", 0.6)
    assert rgb2.shape == (H, W, 3) and w2.shape == (H, W)
    with pytest.raises(ValueError):
        rg.render_overlay(optical, ion, T, "bogus")


def test_registration_json_round_trip_and_hash(tmp_path):
    T = make_T()
    src, dst = landmarks(T, n=6, noise=0.2)
    f = tmp_path / "optical.png"
    f.write_bytes(b"not really an image")
    reg = rg.fit_registration(
        src, dst, "similarity", msi_shape=(NY, NX),
        optical_info={"file": f.name, "sha256": rg.file_sha256(f),
                      "shape": [H, W]})
    p = tmp_path / "reg.json"
    rg.save_registration(p, reg)
    back = rg.load_registration(p)
    assert np.allclose(back.T, reg.T) and back.kind == "similarity"
    assert back.optical["sha256"] == rg.file_sha256(f)
    assert back.loo_rmse_px == pytest.approx(reg.loo_rmse_px)
    p.write_text('{"matrix": [[1, 2]]}')
    with pytest.raises(ValueError):
        rg.load_registration(p)


def test_tic_image_places_sums_on_the_grid():
    spectra = [[np.array([100.0, 200.0]), np.array([1.0, 2.0])],
               [np.array([100.0]), np.array([5.0])]]
    img = rg.tic_image(spectra, [(1, 1, 1), (3, 2, 1)], (2, 3))
    assert img[0, 0] == 3.0 and img[1, 2] == 5.0 and img.sum() == 8.0


def test_world_conversions_and_layer_to_grid():
    xy = np.array([[0.0, 0.0], [10.5, 3.25]])
    f = 6
    assert np.allclose(rg.world_rc_to_msi_xy(rg.msi_xy_to_world_rc(xy, f), f),
                       xy)
    assert np.allclose(rg.msi_xy_to_world_rc([[2, 1]], 4), [[4 + 1.5, 8 + 1.5]])
    grid = np.arange(12).reshape(3, 4)
    up = np.kron(grid, np.ones((5, 5), dtype=int))
    assert (rg.layer_to_msi_grid(up, (3, 4)) == grid).all()
    assert (rg.layer_to_msi_grid(grid, (3, 4)) == grid).all()
    assert rg.layer_to_msi_grid(np.zeros((7, 9)), (3, 4)) is None


def test_pixel_size_parse():
    assert rg.pixel_size_um({"pixel size (x, y) um": ("50.0", "50.0")}) == 50.0
    assert rg.pixel_size_um({}) is None
    assert rg.pixel_size_um({"pixel size (x, y) um": (None, None)}) is None
