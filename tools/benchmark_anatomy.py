#!/usr/bin/env python
"""Anatomy benchmark: register an HE section to the MSI grid and score regions.

Step 1 (always): the HE tissue silhouette is registered to the MSI tissue mask
(similarity transform: scale, rotation, shift; maximum Dice). The tool writes

* ``anatomy_<stamp>_registration.png``  overlay of both outlines on the HE
* ``anatomy_<stamp>_template.png``      the HE warped to the MSI grid
  (upscaled x4) to paint region outlines on in any image editor

Step 2 (``--regions``): the painted image is read (pure red = cortex, pure
green = medulla, pure blue = pelvis / hilum; anything else = unlabelled).
The MSI is segmented (``--k``, fixed seed) and compared with the regions:
adjusted Rand index and normalised mutual information on labelled pixels
away from region borders (``--band`` pixels excluded, the registration
uncertainty), and the best-matching segment per region (Dice). With
``--ions`` (a benchmark_*.csv) the mean signal of every detected ion per region is
reported as enrichment (region mean / mean of the other regions).

Limits stated in the report: the HE is a serial section of unknown pixel size
(scale is estimated from the silhouette), colour alone does not separate
cortex from medulla at thumbnail resolution, and a silhouette-only
registration constrains the interior less than the outline. Regions painted
by a person are an approximate reference, not histological ground truth.
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

REGION_COLOURS = {"cortex": (255, 0, 0), "medulla": (0, 255, 0),
                  "pelvis": (0, 0, 255)}


def check_input_file(path):
    """Fail early with a plain message for missing or empty input files."""
    if not os.path.isfile(path):
        raise SystemExit(f"File not found: {path}")
    if os.path.getsize(path) == 0:
        raise SystemExit(
            f"File is empty (0 bytes): {path}\nIt may be truncated or still "
            "being copied/synced; check its size and the matching .ibd.")
    if path.lower().endswith(".imzml"):
        ibd = os.path.splitext(path)[0] + ".ibd"
        if not os.path.isfile(ibd):
            raise SystemExit(f"Matching .ibd not found next to the imzML: {ibd}")


def he_silhouette(rgb):
    """Tissue mask of an HE image (saturation threshold, largest object)."""
    from scipy import ndimage as ndi
    from skimage import color, filters, morphology
    sat = color.rgb2hsv(rgb)[..., 1]
    m = sat > 0.8 * filters.threshold_otsu(sat)
    lab0, n0 = ndi.label(m)             # drop small objects (version-proof)
    if n0:
        sz = ndi.sum(m, lab0, range(1, n0 + 1))
        small = max(50, m.size // 500)
        m = np.isin(lab0, 1 + np.flatnonzero(sz > small))
    m = ndi.binary_fill_holes(morphology.closing(m, morphology.disk(5)))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def _grid(shape_out, shape_src, p):
    """Source coordinates of every output pixel under parameters ``p``."""
    s, sy, r, tx, ty = p
    cy, cx = (np.array(shape_out) - 1) / 2
    hy, hx = (np.array(shape_src) - 1) / 2
    yy, xx = np.mgrid[:shape_out[0], :shape_out[1]]
    x, y = xx - cx, yy - cy
    c, sn = np.cos(r), np.sin(r)
    return ((sn * x + c * y) * s * sy + hy + ty,
            (c * x - sn * y) * s + hx + tx)


def warp(img, shape_out, p, order=0):
    """Resample ``img`` onto the MSI grid (``shape_out``) with parameters p."""
    from scipy import ndimage as ndi
    yy, xx = _grid(shape_out, img.shape[:2], p)
    if img.ndim == 2:
        return ndi.map_coordinates(img.astype(float), [yy, xx], order=order,
                                   cval=0)
    return np.stack([ndi.map_coordinates(img[..., i].astype(float),
                                         [yy, xx], order=order, cval=1.0)
                     for i in range(img.shape[2])], -1)


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def register(he_mask, msi_mask):
    """Similarity registration by maximum Dice; returns params and checks."""
    from scipy import optimize

    def score(p):
        return dice(warp(he_mask, msi_mask.shape, p) > 0.5, msi_mask)

    s0 = he_mask.shape[1] / msi_mask.shape[1]
    best = None
    for r0 in (-0.15, 0.0, 0.15):
        res = optimize.minimize(lambda p: -score(p), [s0, 1.0, r0, 0, 0],
                                method="Powell",
                                options=dict(xtol=1e-3, ftol=1e-5,
                                             maxiter=3000))
        if best is None or res.fun < best.fun:
            best = res
    p = np.asarray(best.x, float)
    base = -float(best.fun)
    # sensitivity: Dice after shifting by 3 MSI pixels / rotating by 3 deg
    sens = {}
    for name, dp in (("shift_3px", [0, 0, 0, 3 * p[0], 0]),
                     ("rotate_3deg", [0, 0, np.deg2rad(3), 0, 0])):
        sens[name] = round(score(p + np.array(dp)), 4)
    return {"params": p.tolist(), "dice": round(base, 4),
            "scale_he_px_per_msi_px": round(float(p[0]), 3),
            "aspect": round(float(p[1]), 3),
            "rotation_deg": round(float(np.rad2deg(p[2])), 2),
            "dice_if_shifted_3px": sens["shift_3px"],
            "dice_if_rotated_3deg": sens["rotate_3deg"]}


def read_regions(path, shape):
    """Label image (0 none, 1 cortex, 2 medulla, 3 pelvis) on the MSI grid."""
    import matplotlib.image as mpimg
    im = mpimg.imread(path)
    if im.dtype != np.uint8:
        im = (im[..., :3] * 255).round().astype(np.uint8)
    im = im[..., :3].astype(float)
    fy, fx = im.shape[0] / shape[0], im.shape[1] / shape[1]
    if fy != fx or fy != int(fy) or fy < 1:
        raise ValueError(f"regions image {im.shape[:2]} is not an integer "
                         f"multiple of the MSI grid {tuple(shape)}")
    f = int(fy)
    lab = np.zeros(im.shape[:2], int)
    dist = {n: np.linalg.norm(im - np.array(c), axis=-1)
            for n, c in REGION_COLOURS.items()}
    for i, n in enumerate(REGION_COLOURS, 1):
        lab[dist[n] < 90] = i
    # majority vote inside every MSI pixel block
    out = np.zeros(shape, int)
    blocks = lab.reshape(shape[0], f, shape[1], f).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(shape[0], shape[1], f * f)
    for k in range(1, 4):
        cnt = (blocks == k).sum(-1)
        out[cnt > (f * f) / 2] = k
    return out


def _border_free(lab, band):
    from scipy import ndimage as ndi
    keep = lab > 0
    if band > 0:
        for k in np.unique(lab[lab > 0]):
            m = lab == k
            keep &= ~(m & ~ndi.binary_erosion(m, iterations=band))
    return keep


def score_segmentation(seg, regions, band=3, mask=None):
    """ARI / NMI and per-region best-matching segment on interior pixels."""
    from sklearn.metrics import (adjusted_rand_score,
                                 normalized_mutual_info_score)
    keep = _border_free(regions, band) & (seg > 0)
    if mask is not None:
        keep &= np.asarray(mask, bool)      # tissue pixels only
    a, b = regions[keep], seg[keep]
    out = {"n_pixels_scored": int(keep.sum()),
           "n_labelled": int((regions > 0).sum()),
           "border_band_px": band}
    if keep.sum() < 10 or len(np.unique(a)) < 2:
        out["note"] = "too few labelled pixels or only one region"
        return out
    out["ari"] = round(float(adjusted_rand_score(a, b)), 4)
    out["nmi"] = round(float(normalized_mutual_info_score(a, b)), 4)
    names = {v: k for k, v in zip(REGION_COLOURS, (1, 2, 3))}
    best = {}
    for k in np.unique(a):
        m = (regions == k) & keep
        d = [(dice(m, (seg == s) & keep), int(s)) for s in np.unique(b)]
        dv, sv = max(d)
        best[names[int(k)]] = {"best_segment": sv, "dice": round(dv, 4)}
    out["best_match"] = best
    return out


def enrichment(images, names, regions, mask):
    """Mean signal per region and enrichment against the other regions."""
    rows = []
    for img, name in zip(images, names):
        r = {"name": name}
        means = {}
        for k, n in enumerate(REGION_COLOURS, 1):
            m = (regions == k) & mask
            means[n] = float(img[m].mean()) if m.any() else None
        r["mean"] = means
        enr = {}
        for k, n in enumerate(REGION_COLOURS, 1):
            m_in = (regions == k) & mask
            m_out = (regions > 0) & (regions != k) & mask
            if m_in.any() and m_out.any() and img[m_out].mean() > 0:
                enr[n] = round(float(img[m_in].mean() / img[m_out].mean()), 3)
        r["enrichment"] = enr
        rows.append(r)
    return rows


def _msi_mask(sess, roi_path, shape):
    if roi_path:
        import matplotlib.image as mpimg
        im = mpimg.imread(roi_path)
        m = (im[..., 0] if im.ndim == 3 else im) > 0.5
        if m.shape != tuple(shape):
            raise ValueError(f"ROI mask is {m.shape}, MSI image is "
                             f"{tuple(shape)}")
        return m, "roi mask file"
    return sess.pixel_mask(), "all acquired pixels (give --roi-mask for tissue)"


def run(he_path, imzml, out, roi_mask=None, regions=None, ions_csv=None,
        k=4, band=3, seed=0, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer.llm.session import AnalysisSession

    os.makedirs(out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out, f"anatomy_{stamp}")
    rgb = mpimg.imread(he_path)[..., :3]
    if rgb.dtype == np.uint8:
        rgb = rgb.astype(float) / 255
    check_input_file(he_path)
    check_input_file(imzml)
    sess = AnalysisSession(Maldi_MS(imzml))
    shape = tuple(sess.shape)
    msi_mask, mask_src = _msi_mask(sess, roi_mask, shape)
    he_mask = he_silhouette(rgb)
    reg = register(he_mask, msi_mask)
    reg["msi_mask_source"] = mask_src
    p0 = np.asarray(reg["params"])
    he_on_msi = warp(he_mask, shape, p0) > 0.5
    agree = msi_mask & he_on_msi            # tissue in both sources
    reg["scoring_mask_pixels"] = int(agree.sum())
    reg["msi_mask_pixels_outside_he"] = int((msi_mask & ~he_on_msi).sum())
    log(f"registration Dice {reg['dice']}, scale {reg['scale_he_px_per_msi_px']}"
        f" HE px per MSI px, rotation {reg['rotation_deg']} deg")
    rep = {"run": stamp, "registration": reg,
           "limits": ["HE is a serial section, pixel size unknown",
                      "silhouette registration constrains the interior less "
                      "than the outline",
                      "regions are painted by a person, not histology ground "
                      "truth"]}
    p = np.asarray(reg["params"])
    up = 4
    fig, ax = plt.subplots(1, 2, figsize=(10, 6))
    ax[0].imshow(rgb)
    ax[0].set_title("HE")
    wr = warp(rgb, shape, p, 1)
    ax[1].imshow(np.clip(wr, 0, 1))
    from scipy import ndimage as ndi        # outline without matplotlib's
    edge = msi_mask & ~ndi.binary_erosion(msi_mask)   # contour (contourpy)
    rgba = np.zeros(msi_mask.shape + (4,))
    rgba[edge] = (0.0, 1.0, 0.0, 1.0)
    ax[1].imshow(rgba)
    ax[1].set_title(f"HE on MSI grid, MSI mask outline (Dice {reg['dice']})")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(base + "_registration.png", dpi=90)
    plt.close(fig)
    big = warp(rgb, (shape[0] * up, shape[1] * up), _rescale(p, up), 1)
    mpimg.imsave(base + "_template.png", np.clip(big, 0, 1))
    big_mask = np.kron(msi_mask, np.ones((up, up), bool))
    edge = big_mask & ~ndi.binary_erosion(big_mask, iterations=2)
    ref = np.clip(big, 0, 1).copy()
    ref[edge] = (0.0, 1.0, 0.0)
    mpimg.imsave(base + "_template_with_outline.png", ref)
    log("wrote registration overlay and painting template")

    if regions:
        from msi_explorer._segmentation import segment
        reg_lab = read_regions(regions, shape)
        res = segment(sess.spectra, sess.coordinates, k=k, seed=seed,
                      shape=shape)
        seg = np.asarray(res.labels)
        rep["segmentation"] = {"k": k, "seed": seed,
                               **score_segmentation(seg, reg_lab, band, agree)}
        if ions_csv:
            import csv
            from msi_explorer._targeted import batch_ion_images
            with open(ions_csv, newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh)
                        if r["detected"] == "True"]
            mz = [float(r["mz"]) for r in rows]
            imgs = batch_ion_images(sess.spectra, sess.coordinates, mz, 5.0,
                                    unit="ppm", shape=shape)
            rep["enrichment"] = enrichment(imgs, [r["name"] for r in rows],
                                           reg_lab, agree)
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    write_md(base + ".md", rep)
    return rep, base


def _rescale(p, up):
    """Parameters for an output grid ``up`` times finer than the MSI grid."""
    q = np.array(p, float)
    q[0] = p[0] / up
    q[3] = p[3]
    q[4] = p[4]
    return q


def write_md(path, rep):
    g = rep["registration"]
    L = ["# Anatomy benchmark", "",
         "Observation, interpretation and limits are kept apart below.", "",
         "## Registration (HE silhouette to MSI mask)", "",
         f"- Dice of the outlines: **{g['dice']}**; HE pixels per MSI pixel "
         f"{g['scale_he_px_per_msi_px']}, aspect {g['aspect']}, rotation "
         f"{g['rotation_deg']} deg; MSI mask: {g['msi_mask_source']}",
         f"- Sensitivity: Dice falls to {g['dice_if_shifted_3px']} for a "
         f"3-pixel shift and {g['dice_if_rotated_3deg']} for a 3-degree "
         "rotation, so a border band of about 3 pixels is excluded in the "
         "scoring.",
         f"- Scoring uses pixels that are tissue in both sources: "
         f"{g['scoring_mask_pixels']} pixels; "
         f"{g['msi_mask_pixels_outside_he']} MSI-mask pixels lie outside the "
         "warped HE silhouette and are not scored.", ""]
    if "segmentation" in rep:
        s = rep["segmentation"]
        L += ["## Segmentation versus painted regions", "",
              f"- k = {s['k']}, seed {s['seed']}, {s['n_pixels_scored']} "
              f"interior pixels scored ({s['border_band_px']}-pixel border "
              "band excluded)"]
        if "ari" in s:
            L += [f"- ARI {s['ari']}, NMI {s['nmi']}"]
            for n, v in s["best_match"].items():
                L += [f"- {n}: best segment {v['best_segment']}, "
                      f"Dice {v['dice']}"]
        else:
            L += [f"- {s['note']}"]
        L += [""]
    if "enrichment" in rep:
        L += ["## Ion enrichment per region (detected ions)", "",
              "enrichment = region mean / mean of the other labelled regions "
              "(5 ppm windows, raw intensity)", "",
              "| ion | cortex | medulla | pelvis |", "|---|---|---|---|"]
        for r in rep["enrichment"]:
            e = r["enrichment"]
            L += [f"| {r['name']} | {e.get('cortex', '-')} | "
                  f"{e.get('medulla', '-')} | {e.get('pelvis', '-')} |"]
        L += [""]
    L += ["## Limits", ""] + [f"- {x}" for x in rep["limits"]]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("he_image")
    ap.add_argument("imzml")
    ap.add_argument("--roi-mask", help="tissue mask PNG on the MSI grid "
                    "(the benchmark writes *_roi_for_editing.png)")
    ap.add_argument("--regions", help="painted regions PNG (red cortex, "
                    "green medulla, blue pelvis), integer multiple of the "
                    "MSI grid")
    ap.add_argument("--ions", help="benchmark_*.csv for ion enrichment")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--band", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    run(a.he_image, a.imzml, a.out, a.roi_mask, a.regions, a.ions, a.k,
        a.band, a.seed)


if __name__ == "__main__":
    main()
