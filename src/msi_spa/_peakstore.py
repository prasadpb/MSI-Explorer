"""Flat, vectorised storage of many spectra (headless, no Qt).

``PeakStore`` keeps all peaks of an imzML dataset in two flat arrays
(m/z, intensity) plus per-spectrum start offsets and lengths, instead of a
Python list of ``[mz, intensities]`` pairs. It behaves like that list
(``len``, indexing returns ``[mz, intensities]`` *views*, iteration), so
existing code keeps working, and it enables compiled, multi-threaded kernels
for the operations that dominate run time on large datasets:

* window sums for many m/z windows at once (ion images),
* binning to a sparse spectra x bins matrix (segmentation features),
* the mean spectrum of all or selected pixels.

Conventions (identical to the list-based reference implementations in
``_targeted``, ``_segmentation`` and ``_mean_spectrum``):

* a peak is inside a window if ``lo <= m/z <= hi`` (inclusive);
* m/z must be non-decreasing within each spectrum (``is_sorted``); callers
  fall back to the list implementation otherwise;
* sums are accumulated in float64 whatever the storage dtype.
"""
import numpy as np
from numba import njit, prange
from scipy import sparse


class _Row(list):
    """``[mz, intensities]`` of one spectrum; item assignment writes back.

    The two entries are views into the store's flat arrays, so
    ``store[i][1][:] = x`` works like on a list of arrays, and so does
    ``store[i][1] = x`` (same length required).
    """

    def __init__(self, store, mz, inten, ms, is_, ln):
        super().__init__([mz, inten])
        self._t = (store, ms, is_, ln)

    def __setitem__(self, k, value):
        store, ms, is_, ln = self._t
        value = np.asarray(value)
        if value.shape != (ln,):
            raise ValueError("assigned spectrum must keep its length")
        if k in (0, -2):
            store.mz[ms:ms + ln] = value
            store._sorted = None
        elif k in (1, -1):
            store.inten[is_:is_ + ln] = value
        else:
            raise IndexError(k)
        super().__setitem__(k, value)


class PeakStore:
    """All spectra of a dataset in flat arrays.

    Parameters
    ----------
    mz, inten : 1-D ndarray
        flat m/z and intensity values (any float dtype, kept as given).
    mz_start, int_start, length : 1-D int64 ndarray, one entry per spectrum
        spectrum ``i`` is ``mz[mz_start[i]:mz_start[i]+length[i]]`` and
        ``inten[int_start[i]:int_start[i]+length[i]]``. Several spectra may
        share one m/z axis (equal ``mz_start``), as in continuous imzML.
    """

    def __init__(self, mz, inten, mz_start, int_start, length):
        self.mz = np.asarray(mz)
        self.inten = np.asarray(inten)
        self.mz_start = np.asarray(mz_start, dtype=np.int64)
        self.int_start = np.asarray(int_start, dtype=np.int64)
        self.length = np.asarray(length, dtype=np.int64)
        if not (len(self.mz_start) == len(self.int_start) == len(self.length)):
            raise ValueError("offset arrays must have the same length")
        self._sorted = None

    # -- list-like interface ------------------------------------------
    def __len__(self):
        return len(self.length)

    def __getitem__(self, i):
        if isinstance(i, slice):
            # a view on the same flat arrays (no copy), like a list slice
            sub = PeakStore(self.mz, self.inten, self.mz_start[i],
                            self.int_start[i], self.length[i])
            sub._sorted = True if self._sorted else None
            return sub
        n = len(self)
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        ln = int(self.length[i])
        ms = int(self.mz_start[i])
        is_ = int(self.int_start[i])
        return _Row(self, self.mz[ms:ms + ln], self.inten[is_:is_ + ln],
                    ms, is_, ln)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    # -- properties -----------------------------------------------------
    @property
    def shared_axis(self):
        """True if every spectrum uses the same m/z axis."""
        if len(self) == 0:
            return True
        return bool(np.all(self.mz_start == self.mz_start[0])
                    and np.all(self.length == self.length[0]))

    @property
    def is_sorted(self):
        """True if m/z is non-decreasing within every spectrum (cached)."""
        if self._sorted is None:
            ok = np.ones(len(self), dtype=np.bool_)
            _check_sorted(self.mz, self.mz_start, self.length, ok)
            self._sorted = bool(ok.all())
        return self._sorted

    @property
    def nbytes(self):
        return self.mz.nbytes + self.inten.nbytes

    # -- construction ---------------------------------------------------
    @classmethod
    def from_spectra(cls, spectra, dtype=None):
        """Build from a list of ``[mz, intensities]`` (copies the data)."""
        n = len(spectra)
        length = np.array([len(s[0]) for s in spectra], dtype=np.int64)
        for s in spectra:
            if len(s[0]) != len(s[1]):
                raise ValueError("m/z and intensity lengths differ")
        int_start = np.concatenate([[0], np.cumsum(length)])[:n]
        if n and all(len(s[0]) == length[0] for s in spectra) and all(
            s[0] is spectra[0][0] or np.array_equal(s[0], spectra[0][0])
            for s in spectra
        ):
            mz = np.array(spectra[0][0])
            mz_start = np.zeros(n, dtype=np.int64)
        else:
            mz = (np.concatenate([np.asarray(s[0]) for s in spectra])
                  if n else np.empty(0))
            mz_start = int_start.copy()
        inten = (np.concatenate([np.asarray(s[1]) for s in spectra])
                 if n else np.empty(0))
        if dtype is not None:
            inten = inten.astype(dtype, copy=False)
        return cls(mz, inten, mz_start, int_start, length)

    def with_intensities(self, inten):
        """Same layout, other intensity values (e.g. after normalization)."""
        inten = np.asarray(inten)
        if inten.shape != self.inten.shape:
            raise ValueError("intensity array must keep the layout")
        return PeakStore(self.mz, inten, self.mz_start, self.int_start,
                         self.length)

    def to_list(self):
        return [self[i] for i in range(len(self))]


# ---------------------------------------------------------------------
# compiled kernels
# ---------------------------------------------------------------------
@njit(cache=True)
def _lower(arr, start, ln, x):
    """first index in [0, ln] with arr[start+idx] >= x"""
    lo, hi = 0, ln
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[start + mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _upper(arr, start, ln, x):
    """first index in [0, ln] with arr[start+idx] > x"""
    lo, hi = 0, ln
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[start + mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(parallel=True, cache=True)
def _check_sorted(mz, mz_start, length, ok):
    for i in prange(length.shape[0]):
        s = mz_start[i]
        for j in range(1, length[i]):
            if mz[s + j] < mz[s + j - 1]:
                ok[i] = False
                break


@njit(parallel=True, cache=True)
def _window_sums(mz, inten, mz_start, int_start, length, lo, hi, out):
    n = length.shape[0]
    t = lo.shape[0]
    for i in prange(n):
        m0 = mz_start[i]
        i0 = int_start[i]
        ln = length[i]
        for k in range(t):
            a = _lower(mz, m0, ln, lo[k])
            b = _upper(mz, m0, ln, hi[k])
            s = 0.0
            for j in range(a, b):
                s += inten[i0 + j]
            out[k, i] = s


@njit(parallel=True, cache=True)
def _apex_centroid(mz, inten, mz_start, int_start, length, lo, hi, frac,
                   out_mz, out_int, out_edge):
    """Per spectrum: apex in [lo, hi] and the intensity-weighted centroid of
    the contiguous points >= frac * apex around it (NaN if no signal)."""
    for i in prange(length.shape[0]):
        m0 = mz_start[i]
        i0 = int_start[i]
        ln = length[i]
        a = _lower(mz, m0, ln, lo)
        b = _upper(mz, m0, ln, hi)
        out_mz[i] = np.nan
        out_int[i] = 0.0
        out_edge[i] = False
        if b <= a:
            continue
        k = a
        for j in range(a, b):
            if inten[i0 + j] > inten[i0 + k]:
                k = j
        mx = inten[i0 + k]
        if mx <= 0:
            continue
        left = k
        while left - 1 >= 0 and inten[i0 + left - 1] >= frac * mx:
            left -= 1
        right = k
        while right + 1 < ln and inten[i0 + right + 1] >= frac * mx:
            right += 1
        sw = 0.0
        sm = 0.0
        for j in range(left, right + 1):
            w = inten[i0 + j]
            sw += w
            sm += w * mz[m0 + j]
        out_mz[i] = sm / sw
        out_int[i] = mx
        out_edge[i] = (left < a) or (right >= b)


def apex_centroids(store, lo, hi, frac=0.5):
    """Apex intensity, centroid m/z and a "peak touches the window edge" flag
    for every spectrum (window ``lo <= m/z <= hi``)."""
    n = len(store)
    out_mz = np.full(n, np.nan)
    out_int = np.zeros(n)
    out_edge = np.zeros(n, dtype=np.bool_)
    if n:
        _apex_centroid(store.mz, store.inten, store.mz_start,
                       store.int_start, store.length, float(lo), float(hi),
                       float(frac), out_mz, out_int, out_edge)
    return out_mz, out_int, out_edge


@njit(cache=True)
def _bin_index(edges, x):
    lo, hi = 0, edges.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@njit(parallel=True, cache=True)
def _count_bins(mz, inten, mz_start, int_start, length, edges, counts):
    nb = edges.shape[0] - 1
    for i in prange(length.shape[0]):
        c = 0
        last = -1
        for j in range(length[i]):
            if inten[int_start[i] + j] == 0:
                continue
            x = mz[mz_start[i] + j]
            if x != x:
                continue
            b = _bin_index(edges, x)
            if b < 0 or b >= nb:
                continue
            if b != last:
                c += 1
                last = b
        counts[i] = c


@njit(parallel=True, cache=True)
def _fill_bins(mz, inten, mz_start, int_start, length, edges, indptr,
               indices, data):
    nb = edges.shape[0] - 1
    for i in prange(length.shape[0]):
        pos = indptr[i] - 1
        last = -1
        for j in range(length[i]):
            v = inten[int_start[i] + j]
            if v == 0:
                continue
            x = mz[mz_start[i] + j]
            if x != x:
                continue
            b = _bin_index(edges, x)
            if b < 0 or b >= nb:
                continue
            if b != last:
                pos += 1
                indices[pos] = b
                data[pos] = 0.0
                last = b
            data[pos] += v


# ---------------------------------------------------------------------
# public vectorised operations
# ---------------------------------------------------------------------
def window_sums(store, lo, hi):
    """Sum of intensities with ``lo[k] <= m/z <= hi[k]`` per window and
    spectrum; returns float64 array ``(n_windows, n_spectra)``."""
    lo = np.ascontiguousarray(lo, dtype=np.float64)
    hi = np.ascontiguousarray(hi, dtype=np.float64)
    out = np.zeros((len(lo), len(store)), dtype=np.float64)
    if len(store) and len(lo):
        _window_sums(store.mz, store.inten, store.mz_start, store.int_start,
                     store.length, lo, hi, out)
    return out


def ion_images(store, coordinates, targets, tols, shape=None):
    """Ion images ``(n_targets, ny, nx)``; coordinates are 1-based (x, y, z).

    Same definition as ``_targeted.batch_ion_images`` (windows entirely
    outside a spectrum give exactly 0).
    """
    targets = np.asarray(targets, dtype=np.float64)
    tols = np.asarray(tols, dtype=np.float64)
    xs = np.array([c[0] for c in coordinates])
    ys = np.array([c[1] for c in coordinates])
    ny, nx = shape if shape is not None else (int(ys.max()), int(xs.max()))
    sums = window_sums(store, targets - tols, targets + tols)
    images = np.zeros((len(targets), ny, nx))
    images[:, ys - 1, xs - 1] = sums
    return images


def bin_sparse(store, edges):
    """Sum intensities per m/z bin: CSR ``(n_spectra, n_bins)`` float64.

    A peak at ``edges[i] <= m/z < edges[i+1]`` goes to bin ``i``; zero
    intensities and peaks outside the edges are ignored. Needs
    ``store.is_sorted``.
    """
    if not store.is_sorted:
        raise ValueError("m/z must be sorted within each spectrum")
    edges = np.ascontiguousarray(edges, dtype=np.float64)
    n = len(store)
    nb = len(edges) - 1
    counts = np.zeros(n, dtype=np.int64)
    if n:
        _count_bins(store.mz, store.inten, store.mz_start, store.int_start,
                    store.length, edges, counts)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    nnz = int(indptr[-1])
    indices = np.empty(nnz, dtype=np.int64)
    data = np.empty(nnz, dtype=np.float64)
    if nnz:
        _fill_bins(store.mz, store.inten, store.mz_start, store.int_start,
                   store.length, edges, indptr, indices, data)
    return sparse.csr_matrix((data, indices, indptr), shape=(n, nb))


_MAX_SPAN = 60_000_000  # bins of 10**-decimals Da; above this use chunking


@njit(parallel=True, cache=True)
def _spectrum_mz_range(mz, mz_start, length, sel, lo_out, hi_out):
    """Per-selected-spectrum (min, max) of m/z; every entry in ``sel`` must
    have ``length > 0``. Only used when ``store.is_sorted`` is False."""
    for k in prange(sel.shape[0]):
        i = sel[k]
        s = mz_start[i]
        lo = mz[s]
        hi = mz[s]
        for j in range(1, length[i]):
            v = mz[s + j]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        lo_out[k] = lo
        hi_out[k] = hi


@njit(cache=True)
def _merge_accumulate(mz, inten, mz_start, int_start, length, sel, scale, k0,
                       sums, seen):
    """Single compiled pass over every peak of every spectrum in ``sel``:
    accumulate its intensity into ``sums`` at the merged-axis key
    ``round(mz * scale) - k0`` and mark ``seen``. Replaces concatenating all
    selected spectra's m/z and intensity into temporary float64 arrays and
    then calling ``np.bincount``/fancy-index assignment on them -- those
    copies, not the key range in pass 1, are what dominate real multi-
    -million-peak data. Kept serial (no ``prange``): several spectra can
    hash to the same key, and numba has no atomic add for arbitrary CPU
    scatter writes, so parallelising this loop would race."""
    for k in range(sel.shape[0]):
        i = sel[k]
        m0 = mz_start[i]
        i0 = int_start[i]
        ln = length[i]
        for j in range(ln):
            key = int(np.rint(mz[m0 + j] * scale)) - k0
            sums[key] += inten[i0 + j]
            seen[key] = True


def mean_spectrum(store, indices=None, decimals=4):
    """Per-pixel mean spectrum ``(mz, mean, n_used)`` of all/selected spectra.

    Same convention as ``_mean_spectrum.mean_spectrum``: with a shared m/z
    axis the axis is returned unchanged; otherwise peaks are merged on m/z
    rounded to ``decimals`` and the mean is over *pixels* (missing peaks
    count as zero).
    """
    idx = (np.arange(len(store)) if indices is None
           else np.asarray(list(indices), dtype=np.int64))
    n = len(idx)
    if n == 0:
        raise ValueError("The ROI is empty")

    sel_shared = (np.all(store.mz_start[idx] == store.mz_start[idx[0]])
                  and np.all(store.length[idx] == store.length[idx[0]]))
    if sel_shared:
        ln = int(store.length[idx[0]])
        ms = int(store.mz_start[idx[0]])
        axis = store.mz[ms:ms + ln]
        total = np.zeros(ln, dtype=np.float64)
        for a in range(0, n, 256):
            part = idx[a:a + 256]
            block = np.stack([store.inten[s:s + ln] for s in
                              store.int_start[part]]).astype(np.float64)
            total += block.sum(axis=0)
        return axis, total / n, n

    scale = 10.0 ** decimals
    # pass 1: key range. Vectorised: when every spectrum is sorted (the
    # common case -- ``is_sorted`` is cached, so this is free if anything
    # upstream already queried it) the range is just each spectrum's first
    # and last element; otherwise fall back to a compiled full scan, which
    # stays correct for unsorted input. Either way this replaces a
    # per-spectrum Python loop (ms.min()/ms.max() calls, one at a time) that
    # dominated this function's run time on real multi-million-peak data.
    nz = store.length[idx] > 0
    if not nz.any():
        return np.empty(0), np.empty(0), n
    sel = idx[nz]
    if store.is_sorted:
        firsts = store.mz[store.mz_start[sel]]
        lasts = store.mz[store.mz_start[sel] + store.length[sel] - 1]
        kmin, kmax = float(firsts.min()), float(lasts.max())
    else:
        lo_out = np.empty(sel.shape[0], dtype=np.float64)
        hi_out = np.empty(sel.shape[0], dtype=np.float64)
        _spectrum_mz_range(store.mz, store.mz_start, store.length, sel,
                           lo_out, hi_out)
        kmin, kmax = float(lo_out.min()), float(hi_out.max())
    k0 = int(np.rint(kmin * scale))
    span = int(np.rint(kmax * scale)) - k0 + 1
    if span > _MAX_SPAN or k0 < -_MAX_SPAN:
        raise ValueError("m/z range too wide for the fast mean spectrum")
    sums = np.zeros(span, dtype=np.float64)
    seen = np.zeros(span, dtype=np.bool_)
    # pass 2: merge every selected spectrum's peaks onto the shared axis.
    # Binning a peak doesn't care about m/z order within its spectrum (each
    # key is independent), so this runs on ``sel`` regardless of is_sorted.
    _merge_accumulate(store.mz, store.inten, store.mz_start, store.int_start,
                       store.length, sel, scale, k0, sums, seen)
    present = np.flatnonzero(seen)
    return (present + k0) / scale, sums[present] / n, n


# ---------------------------------------------------------------------
# per-spectrum statistics and scaling (used by normalization)
# ---------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _nonzero_stats(inten, int_start, length, total, sumsq, count):
    for i in prange(length.shape[0]):
        t = 0.0
        q = 0.0
        c = 0
        for j in range(length[i]):
            v = inten[int_start[i] + j]
            if v != 0:
                t += v
                q += v * v
                c += 1
        total[i] = t
        sumsq[i] = q
        count[i] = c


@njit(parallel=True, cache=True)
def _nonzero_median(inten, int_start, length, out):
    for i in prange(length.shape[0]):
        tmp = np.empty(length[i], dtype=np.float64)
        c = 0
        for j in range(length[i]):
            v = inten[int_start[i] + j]
            if v != 0:
                tmp[c] = v
                c += 1
        out[i] = np.median(tmp[:c]) if c > 0 else 0.0


@njit(parallel=True, cache=True)
def _window_max(mz, inten, mz_start, int_start, length, lo, hi, out, found):
    for i in prange(length.shape[0]):
        best = 0.0
        hit = False
        for j in range(length[i]):
            x = mz[mz_start[i] + j]
            if x >= lo and x <= hi:
                v = inten[int_start[i] + j]
                if not hit or v > best:
                    best = v
                    hit = True
        out[i] = best
        found[i] = hit


@njit(parallel=True, cache=True)
def _scale_div(inten, int_start, length, divisor, out):
    for i in prange(length.shape[0]):
        d = divisor[i]
        ok = np.isfinite(d) and d > 0.0
        for j in range(length[i]):
            k = int_start[i] + j
            out[k] = inten[k] / d if ok else 0.0


@njit(parallel=True, cache=True)
def _scale_mul(inten, int_start, length, factor, out):
    for i in prange(length.shape[0]):
        f = factor[i]
        for j in range(length[i]):
            k = int_start[i] + j
            out[k] = inten[k] * f


def _float_dtype(store):
    return np.float32 if store.inten.dtype == np.float32 else np.float64


def normalized(store, norm, mz0=121.0444, tol=0.003):
    """Normalise every spectrum; returns ``(new_store, n_unnormalizable)``.

    ``norm``: 'tic' (mean of the non-zero intensities), 'rms' (root mean
    square of the non-zero intensities), 'median' (median of the non-zero
    intensities) or 'peak' (100 / maximum within ``mz0 +/- tol``). A spectrum
    without usable signal (no non-zero value, or no peak in the window) is
    set to zero and counted (only for tic/rms/median, as before).
    """
    n = len(store)
    total = np.zeros(n)
    sumsq = np.zeros(n)
    count = np.zeros(n, dtype=np.int64)
    out = np.empty(store.inten.shape, dtype=_float_dtype(store))
    if norm in ("tic", "rms", "median"):
        if norm == "median":
            div = np.zeros(n)
            _nonzero_median(store.inten, store.int_start, store.length, div)
        else:
            _nonzero_stats(store.inten, store.int_start, store.length, total,
                           sumsq, count)
            with np.errstate(invalid="ignore", divide="ignore"):
                if norm == "tic":
                    div = np.where(count > 0, total / np.maximum(count, 1), 0.0)
                else:
                    div = np.where(count > 0,
                                   np.sqrt(sumsq / np.maximum(count, 1)), 0.0)
        bad = ~(np.isfinite(div) & (div > 0.0))
        _scale_div(store.inten, store.int_start, store.length, div, out)
        return store.with_intensities(out), int(bad.sum())
    if norm == "peak":
        best = np.zeros(n)
        found = np.zeros(n, dtype=np.bool_)
        _window_max(store.mz, store.inten, store.mz_start, store.int_start,
                    store.length, float(mz0 - tol), float(mz0 + tol), best,
                    found)
        factor = np.where(found & (best > 0.0),
                          100.0 / np.where(best > 0.0, best, 1.0), 0.0)
        _scale_mul(store.inten, store.int_start, store.length, factor, out)
        return store.with_intensities(out), 0
    raise ValueError(f"unknown normalization {norm!r}")


# ---------------------------------------------------------------------
# bulk reader for .ibd files
# ---------------------------------------------------------------------
_DTYPES = {"f": "<f4", "d": "<f8", "i": "<i4", "l": "<i8", "q": "<i8",
           "h": "<i2"}


class BulkReadUnsupported(Exception):
    """The file layout cannot be read in bulk; use the per-spectrum loop."""


def store_from_parser(parser):
    """Read all spectra of an opened ``ImzMLParser`` into a ``PeakStore``.

    One sequential pass over the .ibd file into preallocated flat arrays (no
    per-spectrum Python objects); a continuous-mode m/z axis is stored once.
    Raises ``BulkReadUnsupported`` if the layout is not understood.
    """
    try:
        mz_dt = np.dtype(_DTYPES[parser.mzPrecision])
        in_dt = np.dtype(_DTYPES[parser.intensityPrecision])
        f = parser.m
        mz_off = np.asarray(parser.mzOffsets, dtype=np.int64)
        in_off = np.asarray(parser.intensityOffsets, dtype=np.int64)
        mz_len = np.asarray(parser.mzLengths, dtype=np.int64)
        in_len = np.asarray(parser.intensityLengths, dtype=np.int64)
        f.readinto  # noqa: B018  (file object must support readinto)
    except (KeyError, AttributeError, TypeError) as exc:
        raise BulkReadUnsupported(str(exc)) from exc
    n = len(mz_off)
    if not (len(in_off) == len(mz_len) == len(in_len) == n):
        raise BulkReadUnsupported("inconsistent offset lists")
    if np.any(mz_len != in_len):
        raise BulkReadUnsupported("m/z and intensity lengths differ")

    def read_into(dest, offset):
        raw = dest.view(np.uint8)
        f.seek(int(offset))
        got = f.readinto(raw)
        if got != raw.nbytes:
            raise BulkReadUnsupported("unexpected end of .ibd file")

    int_start = np.concatenate([[0], np.cumsum(in_len)])[:n].astype(np.int64)
    inten = np.empty(int(in_len.sum()), dtype=in_dt)
    for i in np.argsort(in_off, kind="stable"):
        if in_len[i]:
            read_into(inten[int_start[i]:int_start[i] + in_len[i]], in_off[i])

    shared = n > 0 and np.all(mz_off == mz_off[0]) and np.all(
        mz_len == mz_len[0])
    if shared:
        mz = np.empty(int(mz_len[0]), dtype=mz_dt)
        if mz_len[0]:
            read_into(mz, mz_off[0])
        mz_start = np.zeros(n, dtype=np.int64)
    else:
        mz = np.empty(int(mz_len.sum()), dtype=mz_dt)
        mz_start = int_start.copy()
        for i in np.argsort(mz_off, kind="stable"):
            if mz_len[i]:
                read_into(mz[mz_start[i]:mz_start[i] + mz_len[i]], mz_off[i])
    return PeakStore(mz, inten, mz_start, int_start, in_len)
