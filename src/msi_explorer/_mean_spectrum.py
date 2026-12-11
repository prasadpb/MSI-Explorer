"""Per-pixel mean spectrum (headless, numpy only)."""
import numpy as np

from ._peakstore import PeakStore
from ._peakstore import mean_spectrum as _fast_mean


def _merge(mz_a, sum_a, mz_b, sum_b):
    """Merge two (mz, sum) pairs on identical m/z keys."""
    mz = np.concatenate([mz_a, mz_b])
    s = np.concatenate([sum_a, sum_b])
    keys, inv = np.unique(mz, return_inverse=True)
    return keys, np.bincount(inv, weights=s, minlength=len(keys))


def _fingerprint(store, decimals):
    """Cheap identity of a PeakStore's content (size + strided checksum)."""
    inten = np.asarray(store.inten)
    step = max(1, inten.size // 4099)
    return (decimals, len(store), int(inten.size),
            float(np.sum(inten[::step], dtype=np.float64)),
            float(inten.max()) if inten.size else 0.0)


def mean_spectrum(spectra, indices=None, decimals=4, chunk=256):
    """
    Mean spectrum over pixels.

    Every selected pixel counts in the denominator N, also pixels that have
    no signal at a given m/z (they contribute zero). The result is therefore
    comparable between regions of different size.

    Parameters
    ----------
    spectra : list
        [[mz, intensities], ...] one entry per pixel
    indices : iterable of int, optional
        pixels to use; default all pixels
    decimals : int
        m/z rounding for spectra that do not share one m/z axis
        (imzML "processed" mode). Not used when all pixels share the axis
        (imzML "continuous" mode), where m/z is returned unchanged.
    chunk : int
        pixels accumulated at a time (bounds memory use)

    Returns
    -------
    mz : ndarray
    mean : ndarray
    n_used : int
        number of pixels averaged

    Raises
    ------
    ValueError
        if no pixel is selected
    """
    if isinstance(spectra, PeakStore):
        key = None
        if indices is None:
            # whole-dataset mean is expensive (~20 s for 2.6 GB) and asked for
            # repeatedly (top peaks, isotope check, compare, GUI): memoise on
            # the store, invalidated when its content changes
            key = _fingerprint(spectra, decimals)
            hit = getattr(spectra, "_mean_cache", None)
            if hit is not None and hit[0] == key:
                mz, mean, n = hit[1]
                return mz.copy(), mean.copy(), n
        try:
            res = _fast_mean(spectra, indices, decimals)
            if key is not None:
                spectra._mean_cache = (key, (res[0].copy(), res[1].copy(),
                                             res[2]))
            return res
        except ValueError as exc:
            if "ROI is empty" in str(exc):
                raise
            # range too wide for the fast path: use the generic loop below
    idx = list(range(len(spectra))) if indices is None else list(indices)
    n = len(idx)
    if n == 0:
        raise ValueError("The ROI is empty")

    first_mz = np.asarray(spectra[idx[0]][0])
    shared = all(
        len(spectra[i][0]) == len(first_mz)
        and np.array_equal(spectra[i][0], first_mz)
        for i in idx
    )

    if shared:
        total = np.zeros(len(first_mz), dtype=float)
        for start in range(0, n, chunk):
            block = [np.asarray(spectra[i][1], dtype=float)
                     for i in idx[start:start + chunk]]
            total += np.sum(block, axis=0)
        return first_mz, total / n, n

    keys = np.empty(0)
    sums = np.empty(0)
    for start in range(0, n, chunk):
        sel = idx[start:start + chunk]
        mz = np.round(np.concatenate([np.asarray(spectra[i][0]) for i in sel]),
                      decimals)
        inten = np.concatenate(
            [np.asarray(spectra[i][1], dtype=float) for i in sel]
        )
        k, inv = np.unique(mz, return_inverse=True)
        s = np.bincount(inv, weights=inten, minlength=len(k))
        keys, sums = _merge(keys, sums, k, s)
    return keys, sums / n, n
