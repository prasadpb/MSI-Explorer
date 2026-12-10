"""Landmark registration of an optical image to the MSI pixel grid
(headless, no Qt / napari).

Conventions (all functions follow them)
---------------------------------------
* Points are (x, y) = (column, row), zero-based, with the pixel *centre* at
  integer values. MSI coordinates are the imzML coordinates minus 1.
* The transform ``T`` is a 3x3 matrix mapping **optical -> MSI** coordinates.
* napari data/world coordinates are (row, col); see ``to_napari_affine``.

Quality is reported as the fit residual *and* as a leave-one-out target
registration error (LOO-TRE): each landmark is predicted by a transform fitted
without it. The fit residual alone underestimates the error (it is exactly 0
for three affine landmarks); LOO-TRE is the number to trust.

Overlays and optical -> MSI region maps involve interpolation or footprint
sampling; they are for display and ROI definition. Quantification always
stays on the MSI grid.
"""
import datetime
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

KINDS = ("affine", "similarity")
MIN_POINTS = {"affine": 3, "similarity": 2}


# ----------------------------------------------------------------------
# geometry helpers
def apply_points(T, points):
    """Apply a 3x3 transform to (n, 2) (x, y) points."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    return p @ T[:2, :2].T + T[:2, 2]


def invert(T):
    return np.linalg.inv(np.asarray(T, dtype=float))


def to_napari_affine(T, factor=1, offset=None):
    """
    napari ``layer.affine`` (3x3, (row, col) order) that shows an optical
    layer in the world space of the ion-image layers.

    Ion images are displayed upscaled by ``factor`` (nearest neighbour), so
    MSI pixel i has its centre at ``factor * i + (factor - 1) / 2``.

    Parameters
    ----------
    T : (3, 3) optical -> MSI transform (x, y)
    factor : int
        display upscaling (SelectionWindow.SCALE_FACTOR)
    offset : float, optional
        default (factor - 1) / 2
    """
    off = (factor - 1) / 2.0 if offset is None else offset
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    world = np.array([[factor, 0, off], [0, factor, off], [0, 0, 1]],
                     dtype=float)
    return swap @ world @ np.asarray(T, dtype=float) @ swap


def _check_points(src, dst, kind):
    src = np.asarray(src, dtype=float).reshape(-1, 2)
    dst = np.asarray(dst, dtype=float).reshape(-1, 2)
    if src.shape != dst.shape:
        raise ValueError("Landmark lists differ in length")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    n = len(src)
    if n < MIN_POINTS[kind]:
        raise ValueError(
            f"{kind} registration needs at least {MIN_POINTS[kind]} "
            f"landmark pairs (got {n})")
    for name, pts in (("optical", src), ("MSI", dst)):
        centred = pts - pts.mean(axis=0)
        s = np.linalg.svd(centred, compute_uv=False)
        if s[0] < 1e-9:
            raise ValueError(f"The {name} landmarks are all the same point")
        if kind == "affine" and s[1] < 1e-3 * s[0]:
            raise ValueError(
                f"The {name} landmarks are collinear: an affine transform "
                "is undetermined. Spread the landmarks over the tissue.")
    return src, dst


def fit_transform(src, dst, kind="affine", allow_reflection=False):
    """
    Least-squares transform mapping ``src`` (optical) to ``dst`` (MSI).

    Parameters
    ----------
    src, dst : (n, 2) arrays of (x, y)
    kind : {"affine", "similarity"}
        affine: 6 parameters, >= 3 non-collinear pairs;
        similarity: rotation, uniform scale, translation (Umeyama), >= 2.
    allow_reflection : bool
        similarity only: also consider a mirrored slide and keep the better
        fit. Off by default: a flip should be a deliberate choice.

    Returns
    -------
    (3, 3) ndarray
    """
    src, dst = _check_points(src, dst, kind)
    if kind == "affine":
        A = np.column_stack([src, np.ones(len(src))])
        coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
        T = np.eye(3)
        T[:2, :] = coef.T
        return T

    def umeyama(s):
        ms, md = s.mean(axis=0), dst.mean(axis=0)
        sc, dc = s - ms, dst - md
        cov = dc.T @ sc / len(s)
        U, D, Vt = np.linalg.svd(cov)
        S = np.eye(2)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[1, 1] = -1
        R = U @ S @ Vt
        var = (sc ** 2).sum() / len(s)
        scale = float(np.trace(np.diag(D) @ S) / var)
        t = md - scale * R @ ms
        T = np.eye(3)
        T[:2, :2] = scale * R
        T[:2, 2] = t
        return T

    T = umeyama(src)
    if allow_reflection:
        flip = np.diag([-1.0, 1.0, 1.0])  # mirror x of the optical image
        Tr = umeyama(src * np.array([-1.0, 1.0])) @ flip
        if _sse(Tr, src, dst) < _sse(T, src, dst):
            T = Tr
    return T


def _sse(T, src, dst):
    return float(((apply_points(T, src) - dst) ** 2).sum())


def decompose(T):
    """
    Scale, rotation, shear and reflection of the linear part of T.

    Returns dict(scale_x, scale_y, anisotropy, rotation_deg, shear,
    reflection); shear = cosine of the angle between the transformed axes
    (0 for orthogonal axes).
    """
    L = np.asarray(T)[:2, :2]
    c0, c1 = L[:, 0], L[:, 1]
    sx, sy = float(np.linalg.norm(c0)), float(np.linalg.norm(c1))
    return {
        "scale_x": sx, "scale_y": sy,
        "anisotropy": max(sx, sy) / min(sx, sy) if min(sx, sy) > 0 else
        float("inf"),
        "rotation_deg": float(np.degrees(np.arctan2(L[1, 0], L[0, 0]))),
        "shear": float(c0 @ c1 / (sx * sy)) if sx * sy > 0 else float("nan"),
        "reflection": bool(np.linalg.det(L) < 0),
    }


def loo_errors(src, dst, kind="affine", allow_reflection=False):
    """
    Leave-one-out prediction error of every landmark (MSI pixels).
    NaN where the reduced set cannot define the transform.
    """
    src, dst = _check_points(src, dst, kind)
    out = np.full(len(src), np.nan)
    for i in range(len(src)):
        keep = np.arange(len(src)) != i
        try:
            T = fit_transform(src[keep], dst[keep], kind, allow_reflection)
        except ValueError:
            continue
        out[i] = np.linalg.norm(apply_points(T, src[i:i + 1])[0] - dst[i])
    return out


# ----------------------------------------------------------------------
@dataclass
class Registration:
    """A fitted registration with its quality report (JSON-serializable)."""

    kind: str
    allow_reflection: bool
    matrix: list
    landmarks_optical: list
    landmarks_msi: list
    residuals_px: list
    rmse_px: float
    loo_errors_px: list
    loo_rmse_px: object  # float or None (not estimable)
    pixel_size_um: object = None
    decomposition: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    optical: dict = field(default_factory=dict)
    msi_shape: object = None
    software_version: str = ""
    created: str = ""

    @property
    def T(self):
        return np.array(self.matrix, dtype=float)


def fit_registration(src, dst, kind="affine", allow_reflection=False,
                     pixel_size_um=None, msi_shape=None, optical_info=None):
    """
    Fit and assess a registration (see module docstring).

    Parameters
    ----------
    src, dst : (n, 2) (x, y) landmarks in optical / MSI pixel coordinates
    pixel_size_um : float, optional
        MSI pixel pitch, to report errors in micrometres
    msi_shape : (ny, nx), optional
        enables the landmark-coverage warning
    optical_info : dict, optional
        file name, sha256, shape of the optical image (recorded verbatim)

    Returns
    -------
    Registration
    """
    src, dst = _check_points(src, dst, kind)
    T = fit_transform(src, dst, kind, allow_reflection)
    res = np.linalg.norm(apply_points(T, src) - dst, axis=1)
    loo = loo_errors(src, dst, kind, allow_reflection)
    finite = np.isfinite(loo)
    loo_rmse = float(np.sqrt(np.mean(loo[finite] ** 2))) if finite.all() \
        and finite.size else None
    dec = decompose(T)
    warns = []
    if loo_rmse is None:
        need = MIN_POINTS[kind] + 1
        warns.append(f"Leave-one-out error not estimable: place at least "
                     f"{need} landmarks for {kind}.")
    if kind == "affine" and (dec["anisotropy"] > 1.15 or abs(dec["shear"]) > 0.1):
        warns.append(
            f"Affine fit has anisotropy {dec['anisotropy']:.2f} and shear "
            f"{dec['shear']:.2f}: check the landmarks, or try similarity if "
            "the image should only be rotated/scaled.")
    if dec["reflection"] and not allow_reflection:
        warns.append("The fitted transform mirrors the image; check that "
                     "landmark pairs are matched in the right order.")
    if msi_shape is not None and len(dst) >= 3:
        try:
            from scipy.spatial import ConvexHull

            area = ConvexHull(dst).volume
            frac = area / (msi_shape[0] * msi_shape[1])
            if frac < 0.25:
                warns.append(
                    f"Landmarks span only {frac:.0%} of the MSI area: "
                    "regions outside are extrapolated.")
        except Exception:  # degenerate hull
            pass
    try:
        from importlib.metadata import version

        ver = version("msi-explorer")
    except Exception:
        ver = "dev"
    return Registration(
        kind=kind, allow_reflection=bool(allow_reflection),
        matrix=T.tolist(), landmarks_optical=src.tolist(),
        landmarks_msi=dst.tolist(), residuals_px=res.tolist(),
        rmse_px=float(np.sqrt(np.mean(res ** 2))),
        loo_errors_px=[None if not np.isfinite(v) else float(v) for v in loo],
        loo_rmse_px=loo_rmse, pixel_size_um=pixel_size_um,
        decomposition=dec, warnings=warns, optical=dict(optical_info or {}),
        msi_shape=None if msi_shape is None else list(msi_shape),
        software_version=ver,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
    )


def save_registration(path, reg):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(reg), f, indent=2)


def load_registration(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    T = np.array(data["matrix"], dtype=float)
    if T.shape != (3, 3):
        raise ValueError("Not a registration file: bad matrix")
    return Registration(**data)


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------
# reference image, warping, ROI mapping, overlay
def tic_image(spectra, coordinates, shape):
    """Sum of intensities per pixel (reference image for landmarks)."""
    img = np.zeros(shape, dtype=float)
    for (mz, inten), c in zip(spectra, coordinates):
        img[int(c[1]) - 1, int(c[0]) - 1] = float(np.sum(inten))
    return img


def _warp(array, M, shape_out, nearest):
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    a = np.asarray(array)
    kind = a.dtype
    if kind.kind in "iub" and a.dtype != np.uint8:
        a = a.astype(np.float32)  # cv2 has no int32 warp; ids < 2**24
    elif kind.kind == "f":
        a = a.astype(np.float32)
    out = cv2.warpAffine(a, M[:2], (shape_out[1], shape_out[0]), flags=flag,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.astype(kind) if nearest and kind.kind in "iub" else out


def warp_to_msi(image, T, msi_shape, nearest=False):
    """Resample an optical image onto the MSI grid (T: optical -> MSI)."""
    return _warp(image, np.asarray(T, dtype=float), msi_shape, nearest)


def warp_to_optical(array, T, optical_shape, nearest=False):
    """Resample an MSI-grid array into optical pixel coordinates."""
    return _warp(array, invert(T), optical_shape, nearest)


def roi_to_msi_mask(optical_labels, T, msi_shape, min_coverage=0.5,
                    erode_px=0, valid=None, n_sub=5):
    """
    Map labelled optical regions onto MSI pixels.

    Every MSI pixel footprint (1 x 1 pixel) is sampled on an ``n_sub`` x
    ``n_sub`` grid, mapped into the optical image and looked up there; a
    pixel gets the region label that covers most of its footprint when that
    coverage is >= ``min_coverage``.

    Parameters
    ----------
    optical_labels : (H, W) int array, 0 = background
    T : (3, 3) optical -> MSI
    msi_shape : (ny, nx)
    min_coverage : float
    erode_px : int
        remove this many pixels from each region boundary (e.g. the
        LOO-TRE, since boundaries are uncertain by about that much)
    valid : (ny, nx) bool, optional
        pixels with an acquired spectrum; others are removed and counted

    Returns
    -------
    labels : (ny, nx) int32
    info : dict(n_pixels {label: n}, n_partial, n_no_spectrum, n_eroded)
    """
    ny, nx = msi_shape
    H, W = optical_labels.shape
    offs = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    inv = invert(T)
    ids = [int(v) for v in np.unique(optical_labels) if v > 0]
    best_cov = np.zeros((ny, nx))
    labels = np.zeros((ny, nx), dtype=np.int32)
    cov_all = {}
    ys, xs = np.mgrid[0:ny, 0:nx]
    sub = np.zeros((ny, nx, n_sub * n_sub), dtype=optical_labels.dtype)
    k = 0
    for dy in offs:
        for dx in offs:
            px = xs + dx
            py = ys + dy
            ox = inv[0, 0] * px + inv[0, 1] * py + inv[0, 2]
            oy = inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]
            ix, iy = np.rint(ox).astype(int), np.rint(oy).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            vals = np.zeros((ny, nx), dtype=optical_labels.dtype)
            vals[ok] = optical_labels[iy[ok], ix[ok]]
            sub[..., k] = vals
            k += 1
    for lab in ids:
        cov = (sub == lab).mean(axis=-1)
        cov_all[lab] = cov
        better = cov > best_cov
        labels[better & (cov >= min_coverage)] = lab
        best_cov = np.where(better, cov, best_cov)
    n_partial = int(((labels > 0) & (best_cov < 0.999)).sum())
    n_eroded = 0
    if erode_px > 0:
        for lab in ids:
            m = labels == lab
            er = ndimage.binary_erosion(m, iterations=int(erode_px),
                                        border_value=0)
            n_eroded += int((m & ~er).sum())
            labels[m & ~er] = 0
    n_no_spec = 0
    if valid is not None:
        bad = (labels > 0) & ~valid
        n_no_spec = int(bad.sum())
        labels[bad] = 0
    info = {
        "n_pixels": {int(lab): int((labels == lab).sum()) for lab in ids},
        "n_partial": n_partial, "n_no_spectrum": n_no_spec,
        "n_eroded": n_eroded, "min_coverage": float(min_coverage),
        "erode_px": int(erode_px),
    }
    return labels, info


PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
    [210, 245, 60], [250, 190, 212],
], dtype=np.uint8)


def render_overlay(optical, layer, T, kind="labels", alpha=0.5,
                   cmap="inferno", valid=None):
    """
    Blend an MSI-grid layer onto the optical image (display only).

    Parameters
    ----------
    optical : (H, W) or (H, W, 3|4) array (uint8 or float 0-1)
    layer : (ny, nx) labels (int, 0 = background) or ion image (float)
    T : optical -> MSI transform
    kind : {"labels", "image"}
        labels: nearest neighbour + fixed palette, only label > 0 is drawn;
        image: bilinear + colormap, scaled to the 99.5th percentile of the
        nonzero pixels; only pixels > 0 (or ``valid``) are drawn
    alpha : float
        opacity of the layer
    valid : (ny, nx) bool, optional

    Returns
    -------
    rgb : (H, W, 3) uint8
    warped : (H, W) array of the layer in optical coordinates
    """
    opt = np.asarray(optical)
    if opt.dtype != np.uint8:
        opt = (np.clip(opt, 0, 1) * 255).astype(np.uint8)
    if opt.ndim == 2:
        opt = np.stack([opt] * 3, axis=-1)
    rgb = opt[..., :3].astype(float).copy()
    H, W = rgb.shape[:2]
    layer = np.asarray(layer)
    if kind == "labels":
        warped = warp_to_optical(layer, T, (H, W), nearest=True)
        draw = warped > 0
        colour = PALETTE[(warped.astype(int) - 1) % len(PALETTE)]
    elif kind == "image":
        vals = layer[layer > 0]
        top = np.percentile(vals, 99.5) if vals.size else 1.0
        scaled = np.clip(layer / (top if top > 0 else 1.0), 0, 1)
        warped = warp_to_optical(scaled.astype(np.float32), T, (H, W))
        support = (valid if valid is not None else layer > 0).astype(
            np.float32)
        draw = warp_to_optical(support, T, (H, W), nearest=True) > 0.5
        from matplotlib import colormaps

        colour = (colormaps[cmap](np.clip(warped, 0, 1))[..., :3] * 255
                  ).astype(np.uint8)
    else:
        raise ValueError("kind must be 'labels' or 'image'")
    rgb[draw] = (1 - alpha) * rgb[draw] + alpha * colour[draw]
    return np.clip(rgb, 0, 255).astype(np.uint8), warped


# ----------------------------------------------------------------------
# napari world <-> MSI coordinates (ion images are displayed upscaled)
def msi_xy_to_world_rc(xy, factor):
    """MSI (x, y) -> napari world (row, col) of the upscaled ion images."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return xy[:, ::-1] * factor + (factor - 1) / 2.0


def world_rc_to_msi_xy(rc, factor):
    """napari world (row, col) -> MSI (x, y); inverse of the above."""
    rc = np.asarray(rc, dtype=float).reshape(-1, 2)
    return ((rc - (factor - 1) / 2.0) / factor)[:, ::-1]


def layer_to_msi_grid(data, msi_shape):
    """
    Bring a displayed 2-D layer back onto the MSI grid.

    Accepts the grid itself or its integer-upscaled (nearest neighbour)
    display; returns None when the shape does not match.
    """
    data = np.asarray(data)
    ny, nx = msi_shape
    if data.shape == (ny, nx):
        return data
    if data.ndim == 2 and data.shape[0] % ny == 0 and \
            data.shape[1] % nx == 0 and \
            data.shape[0] // ny == data.shape[1] // nx:
        f = data.shape[0] // ny
        c = (f - 1) // 2
        return data[c::f, c::f]
    return None


def pixel_size_um(summary):
    """Pixel pitch in um from a dataset summary dict (None if absent)."""
    value = (summary or {}).get("pixel size (x, y) um")
    try:
        return float(value[0])
    except (TypeError, ValueError, IndexError):
        return None
