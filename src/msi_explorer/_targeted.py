"""Targeted ion images for many m/z values at once (headless)."""
import numpy as np

from ._plot_utils import ppm_to_da
from ._peakstore import PeakStore, ion_images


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


def table_rows(keep, targets, annotations, adduct, total, coverage, n_pixels):
    """
    Result table for the kept targets, best first.

    annotations maps the m/z key (as text) to [(name, formula), ...].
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
