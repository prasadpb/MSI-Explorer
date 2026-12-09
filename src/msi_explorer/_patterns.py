"""Spatial pattern classification and co-localization of ion images
(headless, no Qt / napari).

All statistics are computed inside a pixel mask (default: pixels with an
acquired spectrum) on images that are clipped at the 99.5th percentile of the
mask pixels (hot-pixel guard). Mask, clipping, thresholds and the
normalization the images carry are recorded in the result metadata.

Pattern classes are *descriptive* labels from fixed, documented thresholds
on image descriptors; they are not biological conclusions and the thresholds
are meant to be tuned on your own data. Co-localization coefficients are
reported without p-values: neighbouring pixels are not independent, so
the usual significance tests are invalid. Shared normalization (TIC) and a
common spatial trend inflate correlations; a trend-corrected coefficient
(correlation of residuals after a first-order plane fit) is reported next to
the raw one.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

logger = logging.getLogger(__name__)

PATTERNS = (
    "sparse / insufficient signal",
    "hot-spot",
    "gradient",
    "peripheral",
    "central",
    "segment-specific",
    "diffuse / ubiquitous",
    "noise-like",
    "heterogeneous (other)",
)

DEFAULT_THRESHOLDS = {
    "min_pixels": 10,         # nonzero mask pixels needed to judge a pattern
    "min_coverage": 0.01,     # ... and fraction of mask pixels > 0
    "moran_min": 0.2,         # spatial autocorrelation for structured classes
    "hot_half_max_area": 0.10,  # hot-spot: area >= 50% of max is <= this
    "hot_share": 0.25,        # ... and the top 5% of pixels hold >= this
    "gradient_r2": 0.6,       # R2 of the first-order plane fit
    "edge_corr": 0.5,         # |corr(intensity, distance to boundary)|
    "segment_auc": 0.85,      # one-vs-rest AUC of the best segment
    "segment_share": 0.6,     # share of signal inside that segment
    "diffuse_coverage": 0.8,
    "diffuse_cv": 0.5,
}


# ----------------------------------------------------------------------
def tissue_mask(coordinates, shape, labels=None):
    """
    Mask of pixels that were acquired (optionally restricted to segments).

    Parameters
    ----------
    coordinates : list of (x, y, z), 1-based as in imzML
    shape : (ny, nx)
    labels : ndarray (ny, nx), optional
        segmentation labels; label 0 pixels are removed from the mask
    """
    mask = np.zeros(shape, dtype=bool)
    xs = np.array([c[0] for c in coordinates], dtype=int) - 1
    ys = np.array([c[1] for c in coordinates], dtype=int) - 1
    mask[ys, xs] = True
    if labels is not None:
        mask &= np.asarray(labels) > 0
    return mask


def prepare_images(images, mask, clip_percentile=99.5):
    """
    Clean images before the descriptors.

    Non-finite values become 0, negative values are not expected (ion
    images are sums of intensities) and pixels outside the mask are set to 0.
    Each image is clipped at ``clip_percentile`` of its mask pixels.

    Returns
    -------
    ndarray (n, ny, nx) float64
    """
    images = np.nan_to_num(np.asarray(images, dtype=float), nan=0.0,
                           posinf=0.0, neginf=0.0)
    out = np.where(mask[None], images, 0.0)
    for i in range(len(out)):
        vals = out[i][mask]
        if vals.size and (vals > 0).any():
            cap = np.percentile(vals, clip_percentile)
            if cap > 0:
                out[i] = np.minimum(out[i], cap)
    return out


# ----------------------------------------------------------------------
# descriptors
def morans_i(image, mask):
    """
    Moran's I with rook (4-neighbour) contiguity inside the mask.

    About +1 for smooth structure, 0 for spatially random values, -1 for a
    checkerboard. NaN if fewer than 2 pixels or no variance.
    """
    z = np.where(mask, image - image[mask].mean(), 0.0) if mask.any() else None
    if z is None or mask.sum() < 2:
        return float("nan")
    ss = float((z[mask] ** 2).sum())
    if ss <= 0:
        return float("nan")
    num, w = 0.0, 0
    for a, b, ma, mb in (
        (z[:, :-1], z[:, 1:], mask[:, :-1], mask[:, 1:]),
        (z[:-1, :], z[1:, :], mask[:-1, :], mask[1:, :]),
    ):
        both = ma & mb
        num += float((a[both] * b[both]).sum())
        w += int(both.sum())
    if w == 0:
        return float("nan")
    return float(mask.sum() / w * num / ss)


def gini(values):
    """Gini coefficient of non-negative values (0 = even, 1 = one pixel)."""
    v = np.sort(np.asarray(values, dtype=float))
    n, total = len(v), v.sum()
    if n == 0 or total <= 0:
        return 0.0
    return float(2.0 * (np.arange(1, n + 1) * v).sum() / (n * total)
                 - (n + 1.0) / n)


def plane_fit(image, mask):
    """
    First-order plane fit I ~ a + b*col + c*row on the mask pixels.

    Returns
    -------
    r2 : float
    angle_deg : float
        direction of increasing intensity in image coordinates (0 = towards
        +x / right, 90 = towards +y / down)
    residual : ndarray (ny, nx), 0 outside the mask
    """
    rr, cc = np.nonzero(mask)
    y = image[rr, cc]
    if y.size < 3 or np.ptp(y) == 0:
        return 0.0, float("nan"), np.where(mask, image - y.mean(), 0.0) \
            if y.size else np.zeros_like(image)
    A = np.column_stack([np.ones(len(rr)), cc - cc.mean(), rr - rr.mean()])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((res ** 2).sum()) / sst if sst > 0 else 0.0
    angle = float(np.degrees(np.arctan2(coef[2], coef[1])))
    out = np.zeros_like(image)
    out[rr, cc] = res
    return max(r2, 0.0), angle, out


def distance_to_boundary(mask):
    """Distance of each mask pixel to the nearest non-mask pixel,
    scaled to 0-1 (image border counts as boundary)."""
    d = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return d / d.max() if d.max() > 0 else d


def _pearson(a, b):
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def descriptors(image, mask, labels=None, min_segment_pixels=5):
    """
    Spatial descriptors of one ion image inside the mask.

    Parameters
    ----------
    image : ndarray (ny, nx), prepared (see prepare_images)
    mask : ndarray bool (ny, nx)
    labels : ndarray int (ny, nx), optional
        segmentation (0 = background) for the segment descriptors

    Returns
    -------
    dict with n_mask, n_nonzero, coverage, cv, gini, moran_i, hot_share
    (signal share of the top 5 % of pixels), half_max_area (fraction of mask
    pixels >= 50 % of the maximum), n_hot_regions (connected regions >= 50 %
    of the maximum), plane_r2, gradient_angle_deg, edge_corr (Pearson r with
    the distance to the mask boundary: > 0 central, < 0 peripheral),
    best_segment, segment_auc, segment_share (None without labels).
    """
    vals = image[mask]
    n = int(vals.size)
    d = {"n_mask": n, "n_nonzero": int((vals > 0).sum())}
    d["coverage"] = d["n_nonzero"] / n if n else 0.0
    mean = float(vals.mean()) if n else 0.0
    d["cv"] = float(vals.std() / mean) if mean > 0 else float("nan")
    d["gini"] = gini(vals) if n else 0.0
    d["moran_i"] = morans_i(image, mask) if n else float("nan")
    total = float(vals.sum())
    if n and total > 0:
        top = max(int(np.ceil(0.05 * n)), 1)
        d["hot_share"] = float(np.sort(vals)[::-1][:top].sum() / total)
        half = image >= 0.5 * vals.max()
        half &= mask
        d["half_max_area"] = float(half.sum() / n)
        d["n_hot_regions"] = int(ndimage.label(
            half, structure=np.ones((3, 3)))[1])
    else:
        d["hot_share"] = d["half_max_area"] = float("nan")
        d["n_hot_regions"] = 0
    d["plane_r2"], d["gradient_angle_deg"], _ = plane_fit(image, mask)
    d["edge_corr"] = _pearson(vals, distance_to_boundary(mask)[mask]) \
        if n else float("nan")
    d.update(best_segment=None, segment_auc=None, segment_share=None)
    if labels is not None and total > 0:
        lab = labels[mask]
        ranks = rankdata(vals)
        best = None
        for s in np.unique(lab[lab > 0]):
            inside = lab == s
            n_in, n_out = int(inside.sum()), int((~inside).sum())
            if n_in < min_segment_pixels or n_out == 0:
                continue
            auc = float((ranks[inside].sum() - n_in * (n_in + 1) / 2)
                        / (n_in * n_out))
            if best is None or auc > best[1]:
                best = (int(s), auc, float(vals[inside].sum() / total))
        if best is not None:
            d["best_segment"], d["segment_auc"], d["segment_share"] = best
    return d


# ----------------------------------------------------------------------
def classify(desc, thresholds=None):
    """
    Rule-based pattern class, in fixed priority order.

    1. sparse: too few nonzero pixels or too low coverage
    2. structured classes require Moran's I >= moran_min:
       hot-spot (small half-maximum area and high top-5 % share),
       gradient (plane R2), peripheral / central (edge_corr), then
       segment-specific (AUC and signal share of the best segment)
    3. diffuse / ubiquitous: high coverage and low CV
    4. noise-like: Moran's I below moran_min; otherwise heterogeneous (other)

    Returns
    -------
    (pattern, margin) : margin is the smallest relative distance of the
    deciding descriptors to their thresholds (small = borderline call);
    None for the fall-back classes.
    """
    t = dict(DEFAULT_THRESHOLDS)
    t.update(thresholds or {})

    def rel(value, thr, above=True):
        if value is None or not np.isfinite(value):
            return None
        scale = max(abs(thr), 1e-9)
        return (value - thr) / scale if above else (thr - value) / scale

    if desc["n_nonzero"] < t["min_pixels"] or \
            desc["coverage"] < t["min_coverage"]:
        return PATTERNS[0], None
    moran = rel(desc["moran_i"], t["moran_min"])
    if moran is not None and moran >= 0:
        checks = [
            ("hot-spot", [rel(desc["half_max_area"], t["hot_half_max_area"],
                              False), rel(desc["hot_share"], t["hot_share"])]),
            ("gradient", [rel(desc["plane_r2"], t["gradient_r2"])]),
            ("peripheral", [rel(desc["edge_corr"], -t["edge_corr"], False)]),
            ("central", [rel(desc["edge_corr"], t["edge_corr"])]),
            ("segment-specific",
             [rel(desc["segment_auc"], t["segment_auc"]),
              rel(desc["segment_share"], t["segment_share"])]),
        ]
        for name, margins in checks:
            if all(m is not None and m >= 0 for m in margins):
                return name, float(min(margins + [moran]))
    if desc["coverage"] >= t["diffuse_coverage"] and \
            np.isfinite(desc["cv"]) and desc["cv"] <= t["diffuse_cv"]:
        return PATTERNS[6], None
    if moran is None or moran < 0:
        return PATTERNS[7], None
    return PATTERNS[8], None


# ----------------------------------------------------------------------
# co-localization
def colocalization(images, mask, method="pearson"):
    """
    Pairwise image similarity inside the mask.

    Parameters
    ----------
    images : ndarray (n, ny, nx), prepared
    mask : ndarray bool (ny, nx)
    method : {"pearson", "spearman"}
        pearson: pixels where both images are 0 are left out of that pair
        (joint absence is not co-localization); spearman: ranks over all
        mask pixels.

    Returns
    -------
    corr : (n, n) ndarray, NaN where undefined
    n_used : (n, n) ndarray of int, pixels used per pair
    trend_corr : (n, n) ndarray, Pearson r of residuals after removing a
        first-order plane from each image (over all mask pixels)
    """
    X = images[:, mask].astype(float)
    n, p = X.shape
    if method == "spearman":
        R = np.array([rankdata(x) for x in X])
        corr = _corr_matrix(R)
        n_used = np.full((n, n), p, dtype=int)
    elif method == "pearson":
        corr, n_used = _corr_pairwise(X)
    else:
        raise ValueError(f"unknown method {method!r}")
    resid = np.array([plane_fit(im, mask)[2][mask] for im in images])
    ok = resid.std(axis=1) > 0
    trend = np.full((n, n), np.nan)
    if ok.sum() >= 1:
        trend[np.ix_(ok, ok)] = np.corrcoef(resid[ok])
    return corr, n_used, trend


def _corr_matrix(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    sd = np.sqrt((Xc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Xc @ Xc.T) / np.outer(sd, sd)


def _corr_pairwise(X):
    """Pearson over the pixels where at least one of the pair is > 0.
    Zeros outside the union add nothing to the sums, so only n changes."""
    nz = (X > 0).astype(float)
    n_ij = nz.sum(1)[:, None] + nz.sum(1)[None, :] - nz @ nz.T
    s, s2, sxy = X.sum(1), (X ** 2).sum(1), X @ X.T
    with np.errstate(invalid="ignore", divide="ignore"):
        # Sums over the union equal the full sums (zeros elsewhere), so
        # means are sum / n_ij for each member of the pair.
        mx = s[:, None] / n_ij
        my = s[None, :] / n_ij
        cov = sxy / n_ij - mx * my
        vx = s2[:, None] / n_ij - mx ** 2
        vy = s2[None, :] / n_ij - my ** 2
        corr = cov / np.sqrt(vx * vy)
    corr = np.clip(corr, -1.0, 1.0)
    corr[~np.isfinite(corr)] = np.nan
    np.fill_diagonal(corr, np.where((X > 0).any(axis=1), 1.0, np.nan))
    return corr, n_ij.astype(int)


def top_colocalized(index, corr, names, trend_corr=None, n=10, n_used=None):
    """
    Partners of one ion ranked by correlation (descending), excluding itself.

    Returns list of dict(name, r, trend_corrected_r, n_pixels).
    """
    r = np.array(corr[index], dtype=float)
    r[index] = np.nan
    order = [j for j in np.argsort(-np.nan_to_num(r, nan=-2.0))
             if np.isfinite(r[j])][:n]
    return [{
        "name": names[j], "r": float(r[j]),
        "trend_corrected_r": (None if trend_corr is None
                              or not np.isfinite(trend_corr[index, j])
                              else float(trend_corr[index, j])),
        "n_pixels": None if n_used is None else int(n_used[index, j]),
    } for j in order]


# ----------------------------------------------------------------------
# grouping
DESCRIPTOR_FEATURES = ("coverage", "cv", "gini", "moran_i", "hot_share",
                       "half_max_area", "plane_r2", "edge_corr")


def group_images(images, mask, descs=None, method="correlation", k=None,
                 seed=0, max_k=8):
    """
    Data-driven grouping of ions.

    Parameters
    ----------
    method : {"correlation", "descriptor"}
        "correlation": average-linkage hierarchical clustering on 1 - r;
        "descriptor": k-means on z-scored descriptors (needs ``descs``)
    k : int, optional
        number of groups; default = best silhouette over 2..max_k
    seed : int

    Returns
    -------
    groups : ndarray (n,) int, 1 = largest group, 0 = not grouped (no
        variance in the mask, or fewer than 3 usable images)
    k : int
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(images)
    X = images[:, mask]
    usable = np.flatnonzero(X.std(axis=1) > 0)
    groups = np.zeros(n, dtype=int)
    if len(usable) < 3:
        return groups, 0
    if method == "correlation":
        D = 1.0 - np.nan_to_num(np.corrcoef(X[usable]), nan=0.0)
        D = np.clip((D + D.T) / 2, 0.0, 2.0)
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(D, checks=False), method="average")

        def labels_for(kk):
            return fcluster(Z, kk, criterion="maxclust")

        def score(lab):
            return silhouette_score(D, lab, metric="precomputed")
    elif method == "descriptor":
        if descs is None:
            raise ValueError("descriptor grouping needs descs")
        F = np.array([[descs[i][f] for f in DESCRIPTOR_FEATURES]
                      for i in usable], dtype=float)
        F = np.where(np.isfinite(F), F, 0.0)
        sd = F.std(axis=0)
        F = (F - F.mean(axis=0)) / np.where(sd > 0, sd, 1.0)

        def labels_for(kk):
            return KMeans(n_clusters=kk, n_init=10,
                          random_state=seed).fit_predict(F)

        def score(lab):
            return silhouette_score(F, lab)
    else:
        raise ValueError(f"unknown method {method!r}")
    kmax = min(max_k, len(usable) - 1)
    if k is None:
        best = None
        for kk in range(2, kmax + 1):
            lab = labels_for(kk)
            if len(np.unique(lab)) < 2:
                continue
            sc = score(lab)
            if best is None or sc > best[0]:
                best = (sc, kk, lab)
        if best is None:
            return groups, 0
        _, k, lab = best
    else:
        k = int(min(max(k, 2), kmax))
        lab = labels_for(k)
    ids, counts = np.unique(lab, return_counts=True)
    rank = {old: new for new, old in
            enumerate(ids[np.argsort(-counts, kind="stable")], start=1)}
    groups[usable] = [rank[v] for v in lab]
    return groups, int(len(ids))


# ----------------------------------------------------------------------
@dataclass
class PatternResult:
    """Per-ion table, correlation matrices and metadata."""

    rows: list
    corr: np.ndarray
    n_used: np.ndarray
    trend_corr: np.ndarray
    names: list
    metadata: dict = field(default_factory=dict)


def analyze(images, names, mzs, mask, labels=None, thresholds=None,
            group_method="correlation", k=None, corr_method="pearson",
            seed=0, normalization="as extracted (not renormalized)"):
    """
    Describe, classify, group and correlate a stack of ion images.

    Parameters
    ----------
    images : ndarray (n, ny, nx)
    names : list of str
    mzs : list of float (or None)
    mask : ndarray bool (ny, nx)
    labels : ndarray int (ny, nx), optional
        segmentation result (0 = background) for segment descriptors
    thresholds : dict, optional
        overrides of DEFAULT_THRESHOLDS
    group_method, k, corr_method, seed : see group_images / colocalization
    normalization : str
        how the images were normalized; recorded verbatim

    Returns
    -------
    PatternResult
    """
    images = np.asarray(images, dtype=float)
    if images.ndim != 3 or len(images) != len(names):
        raise ValueError("images must be (n, ny, nx) with one name each")
    if images.shape[1:] != mask.shape:
        raise ValueError("mask shape does not match the images")
    if mask.sum() < 10:
        raise ValueError("The mask has fewer than 10 pixels")
    t = dict(DEFAULT_THRESHOLDS)
    t.update(thresholds or {})
    prep = prepare_images(images, mask)
    descs = [descriptors(prep[i], mask, labels) for i in range(len(prep))]
    classes = [classify(d, t) for d in descs]
    groups, n_groups = group_images(prep, mask, descs, group_method, k, seed)
    corr, n_used, trend = colocalization(prep, mask, corr_method)
    rows = []
    for i, (d, (cls, margin)) in enumerate(zip(descs, classes)):
        row = {"name": names[i], "mz": None if mzs is None else mzs[i],
               "pattern": cls, "margin": margin, "group": int(groups[i])}
        row.update(d)
        rows.append(row)
    counts = {c: sum(r["pattern"] == c for r in rows) for c in PATTERNS}
    logger.info("pattern classes: %s", counts)
    meta = {
        "n_images": len(images),
        "pattern_counts": counts,
        "thresholds": t,
        "class_rules": "fixed priority: " + " > ".join(PATTERNS),
        "mask": f"{int(mask.sum())} of {mask.size} pixels",
        "segmentation_used": labels is not None,
        "clipping": "each image clipped at the 99.5th percentile of mask "
                    "pixels; non-finite values set to 0",
        "normalization": normalization,
        "group_method": group_method,
        "n_groups": n_groups,
        "n_ungrouped": int((groups == 0).sum()),
        "correlation": corr_method,
        "correlation_note": (
            "No p-values: neighbouring pixels are not independent. Shared "
            "normalization or a common spatial trend inflates r; compare "
            "with the trend-corrected value."),
        "seed": int(seed),
        "note": "Classes are descriptive patterns from thresholds, not "
                "biological conclusions.",
    }
    return PatternResult(rows, corr, n_used, trend, list(names), meta)
