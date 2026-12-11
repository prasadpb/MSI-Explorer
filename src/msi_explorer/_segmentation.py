"""Unsupervised segmentation of MSI datasets (headless, no Qt / napari).

Pipeline (order of operations is fixed and recorded in the result metadata):

1. bin every spectrum onto a common m/z grid (sum of intensities per bin);
2. pixel normalization on the binned data (TIC, L2 norm or none), rescaled by
   the median pixel norm so values stay on the intensity scale;
3. feature filtering: bins present (> 0) in fewer than ``min_occupancy`` of
   the pixels are dropped, then the ``max_features`` bins of highest variance
   are kept;
4. variance-stabilising transform (sqrt, log1p or none; f(0) = 0, so
   zeros and noise-removed peaks stay exactly 0);
5. method: PCA + k-means, spatially-aware Ward hierarchical clustering on
   the PC scores, or NMF (labels = dominant component).

Segments are descriptive, data-driven partitions. k is a user choice; the
silhouette scan is a heuristic, not a test. Marker tables rank bins by
fold change between a segment and the rest of the pixels, which is circular
by construction (the segments were defined from the same data): use them to
describe segments, not as evidence of differential abundance.
"""
import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from ._peakstore import PeakStore, bin_sparse
from ._plot_utils import ppm_to_da  # noqa: F401  (re-exported for callers)

logger = logging.getLogger(__name__)

METHODS = ("pca_kmeans", "spatial_ward", "nmf")
METHOD_LABELS = {
    "pca_kmeans": "PCA + k-means",
    "spatial_ward": "Spatially-aware hierarchical (Ward)",
    "nmf": "NMF (dominant component)",
}


def _sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as err:  # pragma: no cover - message only
        raise ImportError(
            "Segmentation needs scikit-learn: pip install scikit-learn"
        ) from err


# ----------------------------------------------------------------------
# binning
def make_bins(mz_lo, mz_hi, width, unit="Da"):
    """
    Bin edges covering [mz_lo, mz_hi].

    Parameters
    ----------
    mz_lo, mz_hi : float
    width : float
        bin width in Da (``unit="Da"``, constant) or ppm (``unit="ppm"``,
        geometric grid)
    unit : {"Da", "ppm"}

    Returns
    -------
    ndarray of bin edges (len = n_bins + 1)
    """
    if not (width > 0 and mz_hi > mz_lo > 0):
        raise ValueError("Need 0 < mz_lo < mz_hi and width > 0")
    if unit == "ppm":
        ratio = 1.0 + width * 1e-6
        n = int(np.ceil(np.log(mz_hi / mz_lo) / np.log(ratio)))
        return mz_lo * ratio ** np.arange(n + 1)
    n = int(np.ceil((mz_hi - mz_lo) / width))
    return mz_lo + width * np.arange(n + 1)


def bin_spectra(spectra, edges):
    """
    Sum intensities per m/z bin for every spectrum.

    Parameters
    ----------
    spectra : list of [mz, intensities]
    edges : ndarray
        bin edges; a peak at edges[i] <= m/z < edges[i+1] goes to bin i

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_spectra, n_bins), float64
        intensities outside the edges are ignored
    """
    if isinstance(spectra, PeakStore) and spectra.is_sorted:
        return bin_sparse(spectra, edges)
    nb = len(edges) - 1
    rows, cols, vals = [], [], []
    for r, (mz, inten) in enumerate(spectra):
        mz = np.asarray(mz, dtype=float)
        inten = np.asarray(inten, dtype=float)
        if mz.size == 0:
            continue
        idx = np.searchsorted(edges, mz, side="right") - 1
        ok = (idx >= 0) & (idx < nb) & (inten != 0)
        if not ok.any():
            continue
        rows.append(np.full(int(ok.sum()), r))
        cols.append(idx[ok])
        vals.append(inten[ok])
    if not rows:
        return sparse.csr_matrix((len(spectra), nb))
    return sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(spectra), nb),
    ).tocsr()  # duplicate (row, col) entries are summed


def bin_centres(edges, unit="Da"):
    """Bin centres (arithmetic for Da, geometric for ppm bins)."""
    if unit == "ppm":
        return np.sqrt(edges[:-1] * edges[1:])
    return 0.5 * (edges[:-1] + edges[1:])


# ----------------------------------------------------------------------
# features
@dataclass
class Features:
    """Filtered, normalized feature matrix of the valid (non-empty) pixels."""

    X: sparse.csr_matrix  # normalized, not transformed
    Xt: sparse.csr_matrix  # normalized and transformed (model input)
    mz: np.ndarray  # bin centres of the kept columns
    valid: np.ndarray  # bool (n_spectra,): spectra with signal in the range
    info: dict = field(default_factory=dict)


def _row_scale(X, factors):
    return sparse.diags(factors) @ X


def build_features(spectra, mz_range, bin_width=0.1, unit="Da",
                   normalization="tic", transform="sqrt",
                   min_occupancy=0.01, max_features=2000):
    """
    Binning, normalization, feature filtering and transform (steps 1-4).

    Parameters
    ----------
    spectra : list of [mz, intensities]
    mz_range : (float, float)
        m/z window to bin
    bin_width : float
    unit : {"Da", "ppm"}
    normalization : {"tic", "l2", "none"}
        "tic": divide by the sum of the binned intensities; "l2": by the
        Euclidean norm. Both are multiplied by the median pixel norm.
        Spectra whose norm is 0 (nothing in the window) are excluded.
    transform : {"sqrt", "log1p", "none"}
        applied after normalization; all map 0 to 0.
    min_occupancy : float
        keep bins that are > 0 in at least this fraction of valid pixels
    max_features : int
        then keep this many bins of highest variance (after transform)

    Returns
    -------
    Features
    """
    if normalization not in ("tic", "l2", "none"):
        raise ValueError(f"unknown normalization {normalization!r}")
    if transform not in ("sqrt", "log1p", "none"):
        raise ValueError(f"unknown transform {transform!r}")
    edges = make_bins(mz_range[0], mz_range[1], bin_width, unit)
    B = bin_spectra(spectra, edges)
    n_total = B.shape[0]
    tic = np.asarray(B.sum(axis=1)).ravel()
    norm = tic if normalization != "l2" else np.sqrt(
        np.asarray(B.multiply(B).sum(axis=1)).ravel()
    )
    valid = norm > 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("No spectrum has signal inside the m/z window")
    if n_valid < n_total:
        logger.warning("%d of %d pixels have no signal in the window and "
                       "are excluded (label 0)", n_total - n_valid, n_total)
    B = B[valid]
    scale = 1.0
    if normalization != "none":
        scale = float(np.median(norm[valid]))
        B = _row_scale(B, scale / norm[valid]).tocsr()

    occupancy = np.diff(B.tocsc().indptr) / n_valid
    keep = np.flatnonzero(occupancy >= min_occupancy)
    if keep.size == 0:
        raise ValueError(
            f"No m/z bin is present in >= {min_occupancy:.1%} of pixels"
        )
    n_occupied = int(keep.size)
    B = B[:, keep]
    Bt = B.copy()
    if transform == "sqrt":
        Bt.data = np.sqrt(Bt.data)
    elif transform == "log1p":
        Bt.data = np.log1p(Bt.data)
    mean = np.asarray(Bt.mean(axis=0)).ravel()
    var = np.asarray(Bt.multiply(Bt).mean(axis=0)).ravel() - mean ** 2
    if keep.size > max_features:
        top = np.sort(np.argsort(-var, kind="stable")[:max_features])
        keep, B, Bt = keep[top], B[:, top], Bt[:, top]
    centres = bin_centres(edges, unit)[keep]
    info = {
        "n_pixels_total": int(n_total),
        "n_pixels_used": n_valid,
        "n_pixels_excluded_no_signal": int(n_total - n_valid),
        "n_bins_total": int(len(edges) - 1),
        "n_bins_occupied": n_occupied,
        "n_features": int(keep.size),
        "mz_window": [float(mz_range[0]), float(mz_range[1])],
        "bin_width": float(bin_width),
        "bin_unit": unit,
        "normalization": normalization,
        "normalization_scale": scale,
        "transform": transform,
        "min_occupancy": float(min_occupancy),
        "max_features": int(max_features),
        "order_of_operations": [
            "bin (sum per m/z bin)",
            f"normalize ({normalization}, pixels with norm 0 excluded)",
            "filter bins by occupancy, then by variance",
            f"transform ({transform}; zeros stay 0)",
        ],
        "zero_handling": (
            "Zeros (absent or noise-removed peaks) are real zeros, not "
            "missing values; they enter the TIC as 0 and are not imputed."
        ),
    }
    return Features(X=B.tocsr(), Xt=Bt.tocsr(), mz=centres, valid=valid,
                    info=info)


# ----------------------------------------------------------------------
# geometry
def pixel_grid(coordinates, shape=None):
    """
    Zero-based (row, col) of each spectrum from 1-based imzML (x, y, z).

    Returns
    -------
    rows, cols : ndarray of int
    shape : (ny, nx)
    """
    xs = np.array([c[0] for c in coordinates], dtype=int)
    ys = np.array([c[1] for c in coordinates], dtype=int)
    if shape is None:
        shape = (int(ys.max()), int(xs.max()))
    return ys - 1, xs - 1, tuple(shape)


def grid_connectivity(rows, cols, shape, eight=True):
    """
    Sparse symmetric adjacency (n x n) of pixels sharing an edge/corner.
    Pixels must be unique on the grid.
    """
    n = len(rows)
    index = -np.ones(shape, dtype=np.int64)
    index[rows, cols] = np.arange(n)
    offsets = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if eight else [])
    a, b = [], []
    for dr, dc in offsets:
        r2, c2 = rows + dr, cols + dc
        ok = (r2 >= 0) & (r2 < shape[0]) & (c2 >= 0) & (c2 < shape[1])
        j = np.full(n, -1, dtype=np.int64)
        j[ok] = index[r2[ok], c2[ok]]
        hit = j >= 0
        a.append(np.flatnonzero(hit))
        b.append(j[hit])
    a, b = np.concatenate(a), np.concatenate(b)
    data = np.ones(len(a) * 2, dtype=np.int8)
    return sparse.coo_matrix(
        (data, (np.concatenate([a, b]), np.concatenate([b, a]))),
        shape=(n, n),
    ).tocsr()


# ----------------------------------------------------------------------
# methods
def _relabel_by_size(labels):
    """Labels 1..k, 1 = largest segment (deterministic ordering)."""
    ids, counts = np.unique(labels, return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return np.array([mapping[v] for v in labels], dtype=np.int32)


def _pca(feat, n_components, seed):
    from sklearn.decomposition import PCA

    X = feat.Xt.toarray().astype(np.float32)
    nc = int(min(n_components, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=nc, svd_solver="randomized", random_state=seed)
    return pca.fit_transform(X), pca.explained_variance_ratio_


def fit_labels(feat, method, k, n_components=10, seed=0, rows=None,
               cols=None, shape=None, eight=True, _pcs=None):
    """
    Cluster the valid pixels with one method.

    Returns
    -------
    labels : ndarray (n_valid,), 1..k, 1 = largest segment
    extra : dict with "scores" (n_valid x n_maps maps for display),
        "explained_variance_ratio" (PCA), "loadings"/"component_mz" (NMF),
        "n_graph_components" (Ward), "criterion" (k-selection score)
    """
    _sklearn()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if not 2 <= k <= feat.X.shape[0]:
        raise ValueError("k must be between 2 and the number of pixels")
    extra = {}
    if method in ("pca_kmeans", "spatial_ward"):
        pcs, evr = _pcs if _pcs is not None else _pca(feat, n_components,
                                                      seed)
        extra["scores"] = pcs
        extra["explained_variance_ratio"] = evr
        if method == "pca_kmeans":
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(pcs)
            raw = km.labels_
        else:
            from sklearn.cluster import AgglomerativeClustering

            if rows is None:
                raise ValueError("spatial_ward needs pixel coordinates")
            conn = grid_connectivity(rows[feat.valid], cols[feat.valid],
                                     shape, eight)
            ncomp, _ = csgraph.connected_components(conn, directed=False)
            extra["n_graph_components"] = int(ncomp)
            with warnings.catch_warnings():
                # disconnected tissue pieces: sklearn links them itself
                warnings.simplefilter("ignore", UserWarning)
                raw = AgglomerativeClustering(
                    n_clusters=k, linkage="ward", connectivity=conn
                ).fit_predict(pcs)
        extra["criterion"] = _silhouette(pcs, raw, seed)
        return _relabel_by_size(raw), extra
    from sklearn.decomposition import NMF

    X = feat.Xt.toarray().astype(np.float32)
    max_iter = 500
    model = NMF(n_components=k, init="nndsvda", random_state=seed,
                max_iter=max_iter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # reported in the metadata instead
        W = model.fit_transform(X)
    extra["nmf_converged"] = bool(model.n_iter_ < max_iter)
    extra["nmf_n_iter"] = int(model.n_iter_)
    peak = W.max(axis=0)
    peak[peak == 0] = 1.0
    Wn = W / peak  # components on a common 0-1 scale before the argmax
    raw = Wn.argmax(axis=1) + 1
    raw[W.max(axis=1) == 0] = 0
    labels = np.zeros(len(raw), dtype=np.int32)
    nz = raw > 0
    labels[nz] = _relabel_by_size(raw[nz])
    extra.update(scores=W, loadings=model.components_,
                 component_mz=feat.mz, criterion=float(model.reconstruction_err_),
                 n_unassigned=int((~nz).sum()))
    return labels, extra


def _silhouette(Z, labels, seed, sample=4000):
    """Silhouette in PC space on a seeded subsample; None if undefined."""
    from sklearn.metrics import silhouette_score

    if len(np.unique(labels)) < 2:
        return None
    if len(labels) > sample:
        rng = np.random.RandomState(seed)
        pick = rng.choice(len(labels), sample, replace=False)
        Z, labels = Z[pick], labels[pick]
        if len(np.unique(labels)) < 2:
            return None
    return float(silhouette_score(Z, labels))


def segment_markers(feat, labels, top_n=5, min_coverage=0.2):
    """
    Descriptive marker bins per segment (not a statistical test).

    For every segment, bins are ranked by log2 fold change of the mean
    normalized intensity inside vs. outside the segment, among bins that
    are > 0 in at least ``min_coverage`` of the segment's pixels.

    Returns
    -------
    list of dict(segment, mz, mean_in, mean_out, log2_fc, coverage_in,
    coverage_out, n_pixels)
    """
    # one sparse group-sum for all segments (rows stay CSR: no CSR->CSC
    # conversion of the full matrix, which dominated the run time)
    X = feat.X.tocsr()
    nz = X.copy()
    nz.data = np.ones_like(nz.data)
    eps = 1e-3 * float(X.data.mean()) if X.nnz else 1e-12
    segs = [s for s in np.unique(labels) if s > 0]
    n_all = len(labels)
    if not segs:
        return []
    index = {int(sg): i for i, sg in enumerate(segs)}
    sel = np.flatnonzero(np.isin(labels, segs))
    group = sparse.csr_matrix(
        (np.ones(sel.size), ([index[int(labels[i])] for i in sel], sel)),
        shape=(len(segs), n_all))
    sum_x = np.asarray((group @ X).todense())
    sum_nz = np.asarray((group @ nz).todense())
    tot_x = np.asarray(X.sum(axis=0)).ravel()
    tot_nz = np.asarray(nz.sum(axis=0)).ravel()
    rows = []
    for seg in segs:
        g = index[int(seg)]
        n_in = int((labels == seg).sum())
        n_out = n_all - n_in
        if n_in == 0 or n_out == 0:
            continue
        mean_in = sum_x[g] / n_in
        mean_out = (tot_x - sum_x[g]) / n_out
        cov_in = sum_nz[g] / n_in
        cov_out = (tot_nz - sum_nz[g]) / n_out
        lfc = np.log2((mean_in + eps) / (mean_out + eps))
        cand = np.flatnonzero(cov_in >= min_coverage)
        for j in cand[np.argsort(-lfc[cand], kind="stable")][:top_n]:
            rows.append({
                "segment": int(seg), "mz": float(feat.mz[j]),
                "mean_in": float(mean_in[j]), "mean_out": float(mean_out[j]),
                "log2_fc": float(lfc[j]), "coverage_in": float(cov_in[j]),
                "coverage_out": float(cov_out[j]), "n_pixels": n_in,
            })
    return rows


# ----------------------------------------------------------------------
@dataclass
class SegmentationResult:
    """Label image (0 = background / excluded), maps, markers, metadata."""

    labels: np.ndarray  # (ny, nx) int32
    maps: np.ndarray  # (n_maps, ny, nx) PC scores or NMF components
    map_names: list
    markers: list
    metadata: dict


def _to_image(values, rows, cols, shape, fill=0):
    """Scatter per-pixel values (n,) or (n, m) into (ny, nx) / (m, ny, nx)."""
    if values.ndim == 1:
        out = np.full(tuple(shape), fill, dtype=values.dtype)
        out[rows, cols] = values
        return out
    out = np.full((values.shape[1],) + tuple(shape), fill,
                  dtype=values.dtype)
    out[:, rows, cols] = values.T
    return out


def segment(spectra, coordinates, method="pca_kmeans", k=4, mz_range=None,
            bin_width=0.1, unit="Da", normalization="tic", transform="sqrt",
            min_occupancy=0.01, max_features=2000, n_components=10, seed=0,
            shape=None, eight_connected=True):
    """
    Segment an MSI dataset (steps 1-5 above).

    Parameters
    ----------
    spectra : list of [mz, intensities]
    coordinates : list of (x, y, z), 1-based as in imzML
    method : {"pca_kmeans", "spatial_ward", "nmf"}
    k : int
        number of segments (NMF: number of components)
    mz_range : (float, float), optional
        default: min and max m/z over all spectra
    n_components : int
        PCs kept for k-means / Ward (NMF uses k)
    seed : int
        seeds PCA, k-means, NMF and the silhouette subsample

    Returns
    -------
    SegmentationResult
        ``labels`` is 0 for pixels without data and for spectra with no
        signal in the m/z window (their number is in the metadata).
    """
    if mz_range is None:
        lo = min(float(np.min(s[0])) for s in spectra if len(s[0]))
        hi = max(float(np.max(s[0])) for s in spectra if len(s[0]))
        mz_range = (lo, hi)
    rows, cols, shp = pixel_grid(coordinates, shape)
    feat = build_features(spectra, mz_range, bin_width, unit, normalization,
                          transform, min_occupancy, max_features)
    labels, extra = fit_labels(feat, method, k, n_components, seed, rows,
                               cols, shp, eight_connected)
    r, c = rows[feat.valid], cols[feat.valid]
    label_image = _to_image(labels, r, c, shp, 0)
    scores = extra["scores"]
    if method == "nmf":
        names = [f"NMF component {i + 1}" for i in range(scores.shape[1])]
    else:
        names = [f"PC{i + 1}" for i in range(scores.shape[1])]
    maps = _to_image(scores.astype(np.float32), r, c, shp, np.nan)
    sizes = {int(s): int((labels == s).sum()) for s in np.unique(labels)}
    meta = dict(feat.info)
    meta.update({
        "method": method,
        "method_label": METHOD_LABELS[method],
        "k": int(k),
        "n_components": int(n_components),
        "seed": int(seed),
        "segment_sizes": sizes,
        "criterion": extra.get("criterion"),
        "criterion_name": ("reconstruction error" if method == "nmf"
                           else "silhouette (PC space, subsample)"),
        "pixel_mask": "pixels with signal in the m/z window",
        "note": ("Segments are descriptive, data-driven partitions; marker "
                 "m/z are bin centres (putative, MSI level 3-4 at best)."),
    })
    for key in ("explained_variance_ratio", "n_graph_components",
                "n_unassigned", "nmf_converged", "nmf_n_iter"):
        if key in extra:
            v = extra[key]
            meta[key] = v.tolist() if hasattr(v, "tolist") else v
    if method == "spatial_ward":
        meta["connectivity"] = "8-neighbour" if eight_connected else "4"
    markers = segment_markers(feat, labels)
    logger.info("segmentation %s k=%d: %s", method, k, sizes)
    return SegmentationResult(label_image, maps, names, markers, meta)


def scan_k(spectra, coordinates, method="pca_kmeans", ks=range(2, 9),
           mz_range=None, bin_width=0.1, unit="Da", normalization="tic",
           transform="sqrt", min_occupancy=0.01, max_features=2000,
           n_components=10, seed=0, shape=None, eight_connected=True):
    """
    Criterion for several k, with features (and PCA) computed once.

    Returns
    -------
    list of (k, criterion): silhouette (higher = better separated) for
    PCA/Ward, NMF reconstruction error (lower = better fit; it always falls
    with k, so look for an elbow). A heuristic aid, not a test.
    """
    if mz_range is None:
        lo = min(float(np.min(s[0])) for s in spectra if len(s[0]))
        hi = max(float(np.max(s[0])) for s in spectra if len(s[0]))
        mz_range = (lo, hi)
    rows, cols, shp = pixel_grid(coordinates, shape)
    feat = build_features(spectra, mz_range, bin_width, unit, normalization,
                          transform, min_occupancy, max_features)
    pcs = _pca(feat, n_components, seed) if method != "nmf" else None
    out = []
    for k in ks:
        _, extra = fit_labels(feat, method, k, n_components, seed, rows, cols,
                              shp, eight_connected, _pcs=pcs)
        out.append((int(k), extra["criterion"]))
    return out
