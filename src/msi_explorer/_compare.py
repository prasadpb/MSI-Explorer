"""Compare the same ions across several datasets (headless).

For every ion and dataset the ion image, summary statistics over the
acquired pixels, and the mass offset of the ion's centroid in the dataset's
mean spectrum are computed. Intensities of different datasets are only
comparable when the same normalization was applied; the result lists each
dataset's processing and warns when they differ. Nothing is resampled,
aligned or merged.
"""
from dataclasses import dataclass, field

import numpy as np

from ._mean_spectrum import mean_spectrum
from ._plot_utils import acquired_range, in_range, ppm_to_da
from ._targeted import batch_ion_images


@dataclass
class CompareInput:
    tag: str
    name: str
    spectra: object            # PeakStore or list of [mz, intensities]
    coordinates: object        # 1-based (x, y, z) per spectrum
    shape: tuple               # (ny, nx)
    normalization: str = "original"
    processing: str = "none"


@dataclass
class CompareResult:
    mzs: list
    tags: list
    images: dict               # tag -> (n_ions, ny, nx), 0 where outside
    inside: dict               # tag -> bool array (n_ions,)
    limits: np.ndarray         # shared upper contrast limit per ion
    rows: list
    warnings: list
    meta: dict = field(default_factory=dict)


COLUMNS = ["m/z", "dataset", "in_range", "total_intensity", "mean_intensity",
           "max_intensity", "coverage", "mass_offset_ppm", "normalization",
           "processing", "pixels"]


def _centroid_offsets(spectra, mzs, tols_da):
    """ppm offset of the intensity-weighted centroid of each window in the
    mean spectrum (None where there is no signal)."""
    mz, mean, _ = mean_spectrum(spectra)
    mz = np.asarray(mz, dtype=float)
    mean = np.asarray(mean, dtype=float)
    out = []
    for m, t in zip(mzs, tols_da):
        lo = np.searchsorted(mz, m - t, side="left")
        hi = np.searchsorted(mz, m + t, side="right")
        seg = mean[lo:hi]
        if seg.size and seg.sum() > 0:
            c = float((mz[lo:hi] * seg).sum() / seg.sum())
            out.append((c - m) / m * 1e6)
        else:
            out.append(None)
    return out


def compare_ions(inputs, mzs, tol=5.0, unit="ppm", percentile=99.5,
                 offsets=True):
    """
    Parameters
    ----------
    inputs : list of CompareInput
        at least two datasets
    mzs : sequence of float
        target m/z values
    tol : float
        window half-width in ``unit`` ("ppm" recommended; "Da" only for
        low-resolution data)
    percentile : float
        shared display limit per ion = the largest percentile of the
        acquired pixels over the datasets
    offsets : bool
        also compute the mass offset in each mean spectrum (reads all
        spectra once per dataset)

    Returns
    -------
    CompareResult
    """
    if len(inputs) < 2:
        raise ValueError("Comparison needs at least two datasets")
    if unit not in ("ppm", "Da"):
        raise ValueError("unit must be 'ppm' or 'Da'")
    mzs = [float(m) for m in mzs]
    if not mzs:
        raise ValueError("No m/z values given")
    tags = [d.tag for d in inputs]
    if len(set(tags)) != len(tags):
        raise ValueError("dataset tags must be unique")
    tols = [ppm_to_da(m, tol) if unit == "ppm" else abs(float(tol))
            for m in mzs]

    images, inside, rows, warnings = {}, {}, [], []
    p_vals = np.zeros((len(inputs), len(mzs)))
    for k, d in enumerate(inputs):
        ny, nx = d.shape
        rng = acquired_range(d.spectra)
        ins = np.array([in_range(m, rng) for m in mzs])
        imgs = np.zeros((len(mzs), ny, nx))
        if ins.any():
            imgs[ins] = batch_ion_images(
                d.spectra, d.coordinates, [m for m, i in zip(mzs, ins) if i],
                tol, unit, shape=(ny, nx))
        images[d.tag], inside[d.tag] = imgs, ins
        mask = np.zeros((ny, nx), bool)
        for x, y, *_ in d.coordinates:
            mask[int(y) - 1, int(x) - 1] = True
        npx = int(mask.sum())
        offs = (_centroid_offsets(d.spectra, mzs, tols) if offsets and
                ins.any() else [None] * len(mzs))
        for j, m in enumerate(mzs):
            row = {"m/z": m, "dataset": d.tag, "in_range": bool(ins[j]),
                   "total_intensity": None, "mean_intensity": None,
                   "max_intensity": None, "coverage": None,
                   "mass_offset_ppm": None, "normalization": d.normalization,
                   "processing": d.processing, "pixels": npx}
            if ins[j]:
                v = imgs[j][mask]
                row.update(total_intensity=float(v.sum()),
                           mean_intensity=float(v.mean()),
                           max_intensity=float(v.max()),
                           coverage=float((v > 0).mean()),
                           mass_offset_ppm=offs[j])
                p_vals[k, j] = float(np.percentile(v, percentile))
            rows.append(row)

    limits = p_vals.max(axis=0)
    for j in range(len(mzs)):
        if limits[j] <= 0:
            peak = max((images[t][j].max() for t in tags), default=0.0)
            limits[j] = peak if peak > 0 else 1.0

    # warnings -------------------------------------------------------------
    procs = {d.tag: d.processing for d in inputs}
    norms = {d.tag: d.normalization for d in inputs}
    if len(set(procs.values())) > 1 or len(set(norms.values())) > 1:
        warnings.append(
            "The datasets were processed differently ("
            + "; ".join(f"{t}: {procs[t]}, normalization {norms[t]}"
                        for t in tags)
            + "): intensities are not directly comparable.")
    if all(n == "original" for n in norms.values()):
        warnings.append(
            "No normalization is applied to any dataset: intensities "
            "depend on the total ion yield of each run (matrix, "
            "sensitivity, laser energy). Compare spatial patterns, or "
            "normalize every dataset identically first.")
    for t in tags:
        miss = [m for m, i in zip(mzs, inside[t]) if not i]
        if miss:
            warnings.append(f"{t}: {len(miss)} m/z value(s) outside the "
                            f"acquired range {miss[:5]} (not zero: no data).")
    off = [r["mass_offset_ppm"] for r in rows
           if r["mass_offset_ppm"] is not None]
    if offsets and off and unit == "ppm":
        spread = max(off) - min(off)
        if spread > tol / 2:
            warnings.append(
                f"Mass offsets of the ion centroids span {spread:.1f} ppm "
                f"between datasets (tolerance {tol} ppm): calibration "
                "differences may cut ions out of the window; check the "
                "mass_offset_ppm column.")
    if len({tuple(d.shape) for d in inputs}) > 1:
        warnings.append("The datasets have different image sizes: images "
                        "are not aligned or resampled.")
    meta = {"tolerance": tol, "unit": unit, "limit_percentile": percentile,
            "limits_rule": "per ion: largest percentile over datasets "
                           "(acquired pixels)",
            "datasets": {d.tag: {"name": d.name, "normalization":
                                 d.normalization, "processing": d.processing,
                                 "pixels": len(d.spectra)} for d in inputs}}
    return CompareResult(mzs, tags, images, inside, limits, rows, warnings,
                         meta)


def rows_to_csv_text(rows):
    def fmt(v):
        if v is None:
            return ""
        return f"{v:.6g}" if isinstance(v, float) else str(v)

    lines = [",".join(COLUMNS)]
    for r in rows:
        lines.append(",".join('"%s"' % fmt(r[c]).replace('"', "'")
                              for c in COLUMNS))
    return "\n".join(lines)
