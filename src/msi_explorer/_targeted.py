"""Targeted ion images for many m/z values at once (headless)."""
import numpy as np

from ._plot_utils import ppm_to_da
from ._peakstore import PeakStore, apex_centroids, ion_images


def batch_ion_images(spectra, coordinates, targets_mz, tol, unit="Da",
                     shape=None):
    """
    Ion images for all targets in one pass over the spectra.

    The intensity of a target in a pixel is the sum of all intensities with
    target - tol <= m/z <= target + tol (same definition as
    Maldi_MS.get_ion_image, but windows outside the spectrum are exactly 0).

    Parameters
    ----------
    spectra : list of [mz, intensities]
    coordinates : list of (x, y, z), 1-based as in imzML
    targets_mz : sequence of float
    tol : float
        tolerance (+/-), in Da or ppm
    unit : "Da" or "ppm"
    shape : (ny, nx), optional
        image size; default from the largest coordinates. Give it when
        processing the pixels in chunks, so partial images can be added.

    Returns
    -------
    ndarray, shape (n_targets, ny, nx)
    """
    targets = np.asarray(targets_mz, dtype=float)
    if unit == "ppm":
        tols = np.array([ppm_to_da(t, tol) for t in targets])
    else:
        tols = np.full(len(targets), abs(float(tol)))
    if isinstance(spectra, PeakStore) and spectra.is_sorted:
        return ion_images(spectra, coordinates, targets, tols, shape)
    xs = np.array([c[0] for c in coordinates])
    ys = np.array([c[1] for c in coordinates])
    ny, nx = shape if shape is not None else (int(ys.max()), int(xs.max()))
    images = np.zeros((len(targets), ny, nx))
    for k, (mz, inten) in enumerate(spectra):
        if len(mz) == 0:
            continue
        cs = np.concatenate([[0.0], np.cumsum(np.asarray(inten, dtype=float))])
        lo = np.searchsorted(mz, targets - tols, side="left")
        hi = np.searchsorted(mz, targets + tols, side="right")
        images[:, ys[k] - 1, xs[k] - 1] = cs[hi] - cs[lo]
    return images


def rank_targets(images, by="total", top_n=100):
    """
    Order targets and cut to the top_n.

    Parameters
    ----------
    images : ndarray (n_targets, ny, nx)
    by : "total" (summed intensity) or "coverage" (fraction of pixels > 0)
    top_n : int

    Returns
    -------
    keep : ndarray of int, indices of the kept targets, best first
    n_dropped : int
    total, coverage : ndarrays with one value per target (all targets)
    """
    flat = images.reshape(len(images), -1)
    total = flat.sum(axis=1)
    coverage = (flat > 0).mean(axis=1)
    key = coverage if by == "coverage" else total
    order = np.argsort(-key, kind="stable")
    keep = order[: max(int(top_n), 0)]
    return keep, len(order) - len(keep), total, coverage


def table_rows(keep, targets, annotations, adduct, total, coverage, n_pixels,
               interference=None):
    """
    Result table for the kept targets, best first.

    annotations maps the m/z key (as text) to [(name, formula), ...].
    interference optionally maps the m/z key to a text from
    ``_isobars.find_interferences`` (column "interference").
    """
    rows = []
    for rank, idx in enumerate(keep, start=1):
        key = targets[idx]
        notes = annotations.get(key, [])
        rows.append({
            "rank": rank,
            "m/z": float(key),
            "name": "; ".join(n for n, _ in notes),
            "formula": "; ".join(f for _, f in notes),
            "adduct": adduct,
            "total intensity": float(total[idx]),
            "pixels detected": int(round(coverage[idx] * n_pixels)),
        })
        if interference is not None:
            rows[-1]["interference"] = interference.get(key, "")
    return rows


def split_by_range(targets, rng, margin=0.0):
    """
    Separate targets that lie inside the acquired m/z range from the others.

    targets : sequence of m/z (float or numeric text)
    rng : (low, high) or None
    margin : Da; targets this far outside still count as inside

    Returns (inside_indices, outside_indices) as lists of positions.
    """
    inside, outside = [], []
    for i, t in enumerate(targets):
        mz = float(t)
        if rng is not None and rng[0] - margin <= mz <= rng[1] + margin:
            inside.append(i)
        else:
            outside.append(i)
    return inside, outside


def _apex_centroid_py(mz, inten, lo, hi, frac):
    a = int(np.searchsorted(mz, lo, side="left"))
    b = int(np.searchsorted(mz, hi, side="right"))
    if b <= a:
        return np.nan, 0.0, False
    seg = np.asarray(inten[a:b], dtype=float)
    k = a + int(np.argmax(seg))
    mx = float(inten[k])
    if mx <= 0:
        return np.nan, 0.0, False
    left = k
    while left - 1 >= 0 and inten[left - 1] >= frac * mx:
        left -= 1
    right = k
    while right + 1 < len(mz) and inten[right + 1] >= frac * mx:
        right += 1
    w = np.asarray(inten[left:right + 1], dtype=float)
    return (float(np.sum(w * mz[left:right + 1]) / w.sum()), mx,
            bool(left < a or right >= b))


def mass_error_map(spectra, coordinates, mz, search_ppm=10.0, shape=None,
                   min_rel=0.05, frac=0.5):
    """
    Per-pixel mass error of one ion: centroid of the apex region (contiguous
    points >= ``frac`` x apex) inside +/- ``search_ppm`` of ``mz``.

    Pixels whose apex is below ``min_rel`` x the 99th percentile of the apex
    intensities, or whose peak touches the window edge (truncated peak, the
    centroid would be biased), are excluded from the statistics and counted.

    Returns
    -------
    dict with ``ppm`` (ny, nx) NaN where excluded, ``intensity`` (ny, nx),
    ``used`` (bool image) and ``summary`` (counts, median / robust SD /
    5-95 % range, slope of the error versus log10 intensity, linear x / y
    trends in ppm per 100 pixels).
    """
    xs = np.array([c[0] for c in coordinates])
    ys = np.array([c[1] for c in coordinates])
    ny, nx = shape if shape is not None else (int(ys.max()), int(xs.max()))
    d = mz * search_ppm * 1e-6
    lo, hi = mz - d, mz + d
    if isinstance(spectra, PeakStore):
        cen, apex, edge = apex_centroids(spectra, lo, hi, frac)
    else:
        n = len(spectra)
        cen = np.full(n, np.nan)
        apex = np.zeros(n)
        edge = np.zeros(n, bool)
        for i, (m, y) in enumerate(spectra):
            cen[i], apex[i], edge[i] = _apex_centroid_py(
                np.asarray(m), np.asarray(y), lo, hi, frac)
    has = np.isfinite(cen)
    ref = np.percentile(apex[has], 99) if has.any() else 0.0
    ok = has & (apex >= min_rel * ref) & ~edge
    ppm = np.where(ok, (cen - mz) / mz * 1e6, np.nan)
    img = np.full((ny, nx), np.nan)
    img[ys - 1, xs - 1] = ppm
    inten = np.zeros((ny, nx))
    inten[ys - 1, xs - 1] = apex
    used = np.isfinite(img)
    summary = {
        "mz": float(mz), "search_ppm": float(search_ppm),
        "n_pixels": int(len(cen)), "n_with_peak": int(has.sum()),
        "n_used": int(ok.sum()),
        "n_excluded_low_intensity": int((has & ~edge
                                         & (apex < min_rel * ref)).sum()),
        "n_excluded_truncated_at_window_edge": int((has & edge).sum()),
        "min_apex_intensity": float(min_rel * ref),
        "method": f"centroid of contiguous points >= {frac:.0%} of the "
                  "apex within the search window",
    }
    if ok.sum() >= 10:
        v = ppm[ok]
        med = float(np.median(v))
        summary.update(
            median_ppm=med,
            robust_sd_ppm=float(1.4826 * np.median(np.abs(v - med))),
            p5_ppm=float(np.percentile(v, 5)),
            p95_ppm=float(np.percentile(v, 95)))
        li = np.log10(apex[ok])
        if li.std() > 0:
            summary["slope_ppm_per_decade_intensity"] = float(
                np.polyfit(li, v, 1)[0])
        for name, c in (("x", xs[ok]), ("y", ys[ok])):
            if c.std() > 0:
                summary[f"trend_ppm_per_100px_{name}"] = float(
                    np.polyfit(c, v, 1)[0] * 100)
    return {"ppm": img, "intensity": inten, "used": used, "summary": summary}
