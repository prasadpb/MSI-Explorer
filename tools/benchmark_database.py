"""Benchmark a curated ion database against one imzML dataset (headless).

    python tools/benchmark_database.py data.imzML database.xlsx
        [--out DIR] [--tol 5] [--snr 3] [--sideband-ppm 30] [--seed 0]

For every database entry (m/z, name, formula) the tool reports

* mean-spectrum evidence: apex within +/-``--search-ppm`` of the database m/z,
  signed mass error (ppm, intensity-weighted centroid of the apex region) and
  a *prominence* = apex / 99th percentile of the local-maximum heights in a
  +/-0.5 Da neighbourhood (target window excluded; empirical noise-peak
  level, finite also for sparse profile data)
* ``detected`` = |error| <= tol, prominence >= ``--snr`` and net signal
  (> 3 SD, noise from the side bands) in >= ``--min-pixels`` pixels
* interference: other database entries within 2 FWHM (``--rp`` = resolving
  power at m/z 200, Orbitrap-like 1/sqrt(m/z) scaling) are listed; their
  signal cannot be separated by m/z alone
* image evidence: ion image in a +/-tol ppm window at the database m/z minus
  the mean of two side-band windows (+/- ``--sideband-ppm``), clipped at 0
  ("net image"); fraction of tissue pixels with net signal, on/off-tissue
  ratio
* spatial class of detected ions (`_patterns`, same thresholds as the GUI,
  tuned on simulated data only) on a tissue mask
* for labelled families (names ending ``_M<n>``): raw mass isotopologue
  distribution (MID) of net signal on tissue, observed Mk/M0 versus the
  natural abundance of D (nH x 0.0115 %; the 13C peak lies outside the
  window when the D-13C separation exceeds the tolerance, reported), and
  which isotopologues have isobaric database neighbours
* mass accuracy versus m/z: robust quadratic fit and per-range medians of the
  error of unambiguous, prominent ions

Tissue mask (heuristic, stated in the report): for every pixel the fraction
of detected ions that are above their noise threshold, Otsu-thresholded,
opened, holes filled, small objects removed. ``--roi-mask file`` (.npy or .png,
white/True = tissue, same size as the image) replaces it with your own mask.
The mask is written as ``*_mask.png`` so it can be corrected and fed back.
The report lists database names and m/z but NO file names/paths and no pixel
data. Everything is putative (MSI level 3-4): agreement of m/z with a database
entry is not an identification. Online databases are never contacted.
"""
import argparse
import csv
import datetime
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

C13_D = 1.00335483 - 0.0          # 13C - 12C
D_H = 2.01410177812 - 1.00782503207   # D - H
NAT = {"C": 0.0107, "H": 0.000115, "N": 0.00364, "O": 0.00038}  # M+1 / atom


def read_db(path):
    from msi_explorer._dbio import read_database
    entries, skipped = read_database(path)
    return [(float(mz), name, desc) for mz, name, desc in entries], skipped


def otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    p = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (mt * w - mu) ** 2 / (w * (1 - w))
    var[~np.isfinite(var)] = 0
    return float(centers[int(np.argmax(var))])


def mean_spectrum_evidence(mz, mean, target, search_ppm, nb=0.5,
                           exclude_ppm=15.0):
    """Apex, ppm error and prominence of the mean spectrum near ``target``."""
    d = target * search_ppm * 1e-6
    lo, hi = np.searchsorted(mz, [target - d, target + d])
    if hi - lo < 1:
        return dict(apex_mz=None, ppm=None, apex=0.0, snr=0.0)
    seg = mean[lo:hi]
    k = lo + int(np.argmax(seg))
    apex = float(mean[k])
    keep = np.arange(lo, hi)[mean[lo:hi] >= 0.5 * apex]
    w = mean[keep]
    cen = float(np.sum(mz[keep] * w) / np.sum(w)) if w.sum() > 0 else float(
        mz[k])
    a, b = np.searchsorted(mz, [target - nb, target + nb])
    x, m = mz[a:b], mean[a:b]
    far = np.abs(x - target) > target * exclude_ppm * 1e-6
    x, m = x[far], m[far]
    if m.size > 2:
        left = np.r_[-np.inf, m[:-1]]
        right = np.r_[m[1:], -np.inf]
        peaks = m[(m > left) & (m >= right) & (m > 0)]
    else:
        peaks = np.empty(0)
    null = float(np.percentile(peaks, 99)) if peaks.size >= 5 else (
        float(m.max()) if m.size else 0.0)
    prom = apex / null if null > 0 else (float("inf") if apex > 0 else 0.0)
    return dict(apex_mz=cen, ppm=(cen - target) / target * 1e6, apex=apex,
                snr=float(prom))


def fwhm_ppm(mz, rp200):
    """FWHM in ppm for an Orbitrap-like R(m) = R200 * sqrt(200 / m)."""
    return 1e6 / (rp200 * np.sqrt(200.0 / mz))


def natural_m1(formula):
    """First-order natural M+1 (13C, 2H, 15N, 17O) relative to M0."""
    from msi_explorer._formulas import parse_formula
    c = parse_formula(formula)
    return sum(c.get(el, 0) * f for el, f in NAT.items())


def natural_d(formula):
    """Natural abundance of one 2H relative to M0 (nH x 0.0115 %)."""
    from msi_explorer._formulas import parse_formula
    return parse_formula(formula).get("H", 0) * 0.000115


def family(name):
    m = re.match(r"^(.*)_M(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def build_tissue_mask(net, det_idx, acquired, noise_thr=None):
    """Tissue mask from detected-ion images (heuristic); see module doc.

    Score per pixel = fraction of the (broadly detected) ions that are above
    their noise threshold there. A count cannot be dominated by a few hot
    spots (the previous sum of normalised images was), and off-tissue pixels
    have almost no ion above noise.
    """
    from scipy import ndimage as ndi

    ions = [i for i in det_idx
            if (net[i][acquired] > (0 if noise_thr is None
                                    else noise_thr[i])).mean() > 0.05]
    if not ions:
        return acquired.copy(), 0.0
    score = np.zeros(acquired.shape)
    for i in ions:
        thr = 0.0 if noise_thr is None else noise_thr[i]
        score += (net[i] > thr)
    score /= len(ions)
    thr = otsu(score[acquired])
    mask = acquired & (score > thr)
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    if n:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        min_obj = min(200, max(5, 0.005 * acquired.sum()))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= min_obj]
        mask = np.isin(lab, keep)
    mask &= acquired
    if mask.sum() < 0.01 * acquired.sum():      # degenerate: keep everything
        mask = acquired.copy()
    return mask, thr


def load_roi_mask(path, shape):
    if path.lower().endswith(".npy"):
        m = np.load(path) > 0
    else:
        import matplotlib.image as mpimg
        im = mpimg.imread(path)
        m = (im[..., 0] if im.ndim == 3 else im) > 0.5
    if m.shape != tuple(shape):
        raise ValueError(f"ROI mask is {m.shape}, image is {tuple(shape)}")
    return m


def pixel_counts(spectra, coords, shape, acquired, targets, tol,
                 sideband_ppm, chunk=60):
    """Number of acquired pixels above 3 SD (noise from the side bands) for
    each target; no images are kept (decoys)."""
    from msi_explorer._targeted import batch_ion_images

    out = np.zeros(len(targets), dtype=int)
    offs = (1 - sideband_ppm * 1e-6, 1.0, 1 + sideband_ppm * 1e-6)
    for a in range(0, len(targets), chunk):
        t = np.asarray(targets[a:a + chunk], float)
        st = np.concatenate([batch_ion_images(spectra, coords, t * o, tol,
                                              "ppm", shape) for o in offs])
        n = len(t)
        lo, ce, up = st[:n], st[n:2 * n], st[2 * n:]
        for i in range(n):
            ds = (lo[i] - up[i])[acquired]
            sig = 1.4826 * np.median(np.abs(ds - np.median(ds))) / np.sqrt(2)
            thr = 3 * sig * np.sqrt(1.5) if sig > 0 else 0.0
            d = (ce[i] - (lo[i] + up[i]) / 2)[acquired]
            out[a + i] = int((d > thr).sum())
    return out


def make_decoys(mzs, per_entry, rng, min_ppm=40.0, max_ppm=300.0,
                avoid_ppm=25.0):
    """Decoy m/z values: random offsets of +/-(min..max) ppm from each entry,
    at least ``avoid_ppm`` from every database m/z (so a real entry is not
    mistaken for a decoy)."""
    mzs = np.asarray(mzs, float)
    out = []
    for m in mzs:
        got = 0
        while got < per_entry:
            u = rng.uniform(min_ppm, max_ppm) * rng.choice([-1, 1])
            c = m * (1 + u * 1e-6)
            if np.min(np.abs(mzs - c) / c * 1e6) > avoid_ppm:
                out.append(c)
                got += 1
    return np.array(out)


def run(imzml, dbpath, out, tol=5.0, snr_min=3.0, sideband_ppm=30.0,
        search_ppm=10.0, seed=0, rp=120000.0, min_pixels=100,
        roi_mask=None, log=print):
    from msi_explorer import _patterns
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer._targeted import batch_ion_images
    from msi_explorer.llm.session import AnalysisSession

    rep = {"run": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "parameters": dict(tol_ppm=tol, min_prominence=snr_min,
                              sideband_ppm=sideband_ppm,
                              search_ppm=search_ppm, seed=seed,
                              resolving_power_at_200=rp,
                              min_pixels=min_pixels,
                              roi_mask=bool(roi_mask))}
    t0 = time.perf_counter()
    entries, skipped = read_db(dbpath)
    rep["database"] = {"n_entries": len(entries),
                       "n_rows_skipped": len(skipped)}
    ms = Maldi_MS(imzml)
    sess = AnalysisSession(ms)
    spectra, coords, shape = sess.spectra, sess.coordinates, sess.shape
    rep["dataset"] = {"n_spectra": len(spectra), "shape": list(shape),
                      "centroid_mode": bool(ms.check_centroid()),
                      "normalization": ms.norm_type,
                      "processing": "none (raw spectra as loaded)"
                      if not ms.processing_log else str(ms.processing_log)}
    lo_mz, hi_mz = sess.mz_range
    inside = [e for e in entries if lo_mz + 1 <= e[0] <= hi_mz - 1]
    rep["database"]["n_outside_acquired_range"] = len(entries) - len(inside)
    log(f"{len(inside)} entries inside m/z {lo_mz:.1f}-{hi_mz:.1f}; "
        "mean spectrum ...")
    mz, mean = sess.mean_spectrum()
    mz = np.asarray(mz, float)
    mean = np.asarray(mean, float)

    rows = []
    for mzt, name, formula in inside:
        r = {"mz": mzt, "name": name, "formula": formula}
        r.update(mean_spectrum_evidence(mz, mean, mzt, search_ppm))
        r["fwhm_ppm"] = float(fwhm_ppm(mzt, rp))
        rows.append(r)

    # entries that cannot be separated by m/z (within 2 FWHM)
    arr = np.array([r["mz"] for r in rows])
    for i, r in enumerate(rows):
        d = np.abs(arr - r["mz"]) / r["mz"] * 1e6
        near = [j for j in np.flatnonzero(d <= 2 * r["fwhm_ppm"]) if j != i]
        r["interferers"] = [f"{rows[j]['name']} ({(arr[j]-r['mz'])/r['mz']*1e6:+.1f} ppm)"
                            for j in near]
    rep["database"]["same_mz_within_tol"] = [
        (rows[i]["name"], rows[j]["name"], round(rows[i]["mz"], 4))
        for i in range(len(rows)) for j in range(i + 1, len(rows))
        if abs(arr[i] - arr[j]) / arr[i] * 1e6 <= tol]
    rep["database"]["n_with_isobaric_neighbours"] = sum(
        bool(r["interferers"]) for r in rows)

    # target-decoy: how often does a random m/z pass the same rules?
    rng = np.random.default_rng(seed)
    per_entry = 4
    acquired0 = _patterns.tissue_mask(coords, shape)
    decoys = make_decoys([r["mz"] for r in rows], per_entry, rng)
    dec = [mean_spectrum_evidence(mz, mean, float(m), search_ppm)
           for m in decoys]
    dec_px = pixel_counts(spectra, coords, shape, acquired0, decoys, tol,
                          sideband_ppm)
    mass_ok = np.array([d["ppm"] is not None and abs(d["ppm"]) <= tol
                        for d in dec])
    prom_ok = np.array([d["snr"] >= snr_min for d in dec])
    pix_ok = dec_px >= min_pixels
    rep["decoys"] = {
        "n_decoys": int(len(decoys)),
        "pass_mass_and_pixels": float((mass_ok & pix_ok).mean()),
        "pass_all_criteria": float((mass_ok & pix_ok & prom_ok).mean()),
        "note": "decoys are random m/z 40-300 ppm from an entry and >= 25 "
                "ppm from every entry; a real peak can still sit there, so "
                "the rates are upper bounds of the false-detection rate"}

    # images: centre, lower and upper side band
    targets = np.array([r["mz"] for r in rows])
    offs = (1 - sideband_ppm * 1e-6, 1.0, 1 + sideband_ppm * 1e-6)
    stack = np.concatenate([batch_ion_images(spectra, coords, targets * o,
                                             tol, "ppm", shape)
                            for o in offs])
    n = len(rows)
    lower, centre, upper = stack[:n], stack[n:2 * n], stack[2 * n:]
    diff = centre - (lower + upper) / 2
    net = np.clip(diff, 0, None)
    acquired = _patterns.tissue_mask(coords, shape)

    # pixel evidence: > 3 SD (noise estimated from the side bands)
    for i, r in enumerate(rows):
        # noise from the two side bands only (they carry no target signal, so
        # the estimate does not grow when the ion covers most pixels):
        # var(centre - mean(sides)) = 1.5 sigma^2, var(lower - upper) = 2 sigma^2
        ds = (lower[i] - upper[i])[acquired]
        sigma = 1.4826 * np.median(np.abs(ds - np.median(ds))) / np.sqrt(2)
        thr = 3 * sigma * np.sqrt(1.5) if sigma > 0 else 0.0
        d = diff[i][acquired]
        r["n_pixels_above_noise"] = int((d > thr).sum())
        r["_noise_thr"] = float(thr)
        mass_pix = bool(r["ppm"] is not None and abs(r["ppm"]) <= tol
                        and r["n_pixels_above_noise"] >= min_pixels)
        r["supported"] = mass_pix          # mass + pixel evidence only
        r["detected"] = bool(mass_pix and r["snr"] >= snr_min)
    det_idx = [i for i, r in enumerate(rows) if r["detected"]]
    ppms = np.array([rows[i]["ppm"] for i in det_idx])
    n_det = len(det_idx)
    rep["detection"] = {
        "n_tested": len(rows), "n_detected": n_det,
        "n_detected_without_isobaric_neighbours": sum(
            not rows[i]["interferers"] for i in det_idx),
        "fraction": n_det / max(len(rows), 1),
        "median_ppm": float(np.median(ppms)) if ppms.size else None,
        "mad_ppm": float(1.4826 * np.median(np.abs(ppms - np.median(ppms))))
        if ppms.size else None,
        "criterion": f"|error| <= {tol} ppm, prominence >= {snr_min}, "
                     f">= {min_pixels} pixels > 3 SD above the side bands"}
    n_sup = sum(r["supported"] for r in rows)
    d = rep["decoys"]
    rep["detection"]["n_supported_mass_and_pixels"] = n_sup
    # entries whose apex centroids lie within 1 ppm share one physical peak
    cens = sorted(rows[i]["apex_mz"] for i in det_idx
                  if rows[i].get("apex_mz") is not None)
    n_peaks = 0
    prev = None
    for c in cens:
        if prev is None or (c - prev) / prev * 1e6 > 1.0:
            n_peaks += 1
        prev = c
    rep["detection"]["n_distinct_peaks_detected"] = n_peaks
    rep["detection"]["n_supported_not_detected"] = n_sup - n_det
    rep["detection"]["est_false_detections_all_criteria"] = (
        d["pass_all_criteria"] * len(rows))
    rep["detection"]["est_false_detections_mass_and_pixels"] = (
        d["pass_mass_and_pixels"] * len(rows))
    log(f"detected {n_det}/{len(rows)}; median error "
        f"{rep['detection']['median_ppm']} ppm")

    # mass accuracy versus m/z (unambiguous, prominent ions only)
    good = [i for i in det_idx if not rows[i]["interferers"]
            and rows[i]["snr"] >= 10 and rows[i]["n_pixels_above_noise"]
            >= 1000]
    acc = {"n_used": len(good)}
    if len(good) >= 10:
        x = np.array([rows[i]["mz"] for i in good])
        y = np.array([rows[i]["ppm"] for i in good])
        keep = np.ones(len(x), bool)
        for _ in range(5):
            c = np.polyfit(x[keep], y[keep], 2)
            res = y - np.polyval(c, x)
            sd = 1.4826 * np.median(np.abs(res[keep]))
            keep = np.abs(res) <= max(3 * sd, 0.2)
        acc.update(quadratic_ppm_vs_mz=[float(v) for v in c],
                   residual_robust_sd_ppm=float(sd),
                   raw_robust_sd_ppm=float(
                       1.4826 * np.median(np.abs(y - np.median(y)))),
                   by_range={})
        for lo, hi in [(60, 100), (100, 130), (130, 160), (160, 200),
                       (200, 250), (250, 320), (320, 520)]:
            sel = (x >= lo) & (x < hi)
            if sel.sum():
                acc["by_range"][f"{lo}-{hi}"] = {
                    "n": int(sel.sum()),
                    "median_ppm": float(np.median(y[sel]))}
        for r in rows:
            r["ppm_after_quadratic"] = (None if r["ppm"] is None else float(
                r["ppm"] - np.polyval(c, r["mz"])))
    rep["mass_accuracy"] = acc

    # tissue mask
    if roi_mask:
        tissue = load_roi_mask(roi_mask, shape) & acquired
        rep["tissue_mask"] = {"method": "user-supplied ROI mask"}
    elif n_det >= 3:
        tissue, thr = build_tissue_mask(
            net, det_idx, acquired, [r["_noise_thr"] for r in rows])
        rep["tissue_mask"] = {
            "method": "per-pixel fraction of detected ions above their "
                      "noise threshold, Otsu, opening, hole fill, small "
                      "objects removed"}
    else:
        tissue = acquired
        rep["tissue_mask"] = {"method": "all acquired pixels (too few "
                                        "detected ions)"}
    rep["tissue_mask"].update(
        tissue_pixels=int(tissue.sum()), acquired_pixels=int(acquired.sum()),
        fraction=float(tissue.sum() / max(acquired.sum(), 1)))
    off = acquired & ~tissue
    for i, r in enumerate(rows):
        im = net[i]
        r["net_total_on_tissue"] = float(im[tissue].sum())
        r["tissue_pixel_fraction_positive"] = float(
            (diff[i][tissue] > 0).mean()) if tissue.any() else 0.0
        mon = float(im[tissue].mean()) if tissue.any() else 0.0
        mof = float(im[off].mean()) if off.any() else float("nan")
        r["on_off_ratio"] = (mon / mof if mof > 0 else
                             (float("inf") if mon > 0 else float("nan")))
        r["background_like"] = bool(r["on_off_ratio"] < 3.0)

    # spatial classes of detected ions (same engine as the GUI)
    classes = {}
    if len(det_idx) >= 2 and tissue.sum() >= 10:
        res = _patterns.analyze(
            net[det_idx], [rows[i]["name"] for i in det_idx],
            [rows[i]["mz"] for i in det_idx], tissue, seed=seed,
            normalization="none (raw net ion images)")
        for i, pr in zip(det_idx, res.rows):
            rows[i]["pattern"] = pr["pattern"]
            rows[i]["pattern_margin"] = pr["margin"]
            classes[pr["pattern"]] = classes.get(pr["pattern"], 0) + 1
    rep["pattern_classes"] = classes

    # labelled families
    fams = {}
    for r in rows:
        f, k = family(r["name"])
        if f is not None:
            fams.setdefault(f, {})[k] = r
    fam_out = []
    for f, d in sorted(fams.items()):
        if 0 not in d:
            continue
        ks = sorted(d)
        sig = np.array([d[k]["net_total_on_tissue"] for k in ks])
        mid = sig / sig.sum() if sig.sum() > 0 else sig
        nat = natural_d(d[0]["formula"])
        obs = [(sig[j] / sig[0]) if sig[0] > 0 else None
               for j in range(len(ks))]
        sep = ((D_H - C13_D) / d[0]["mz"] * 1e6) if len(ks) > 1 else None
        fam_out.append({
            "family": f, "isotopologues": ks, "mid_on_tissue": mid.tolist(),
            "Mk_over_M0_observed": obs,
            "D1_over_M0_natural": nat,
            "D_vs_13C_separation_ppm": sep,
            "13C_peak_outside_window": (sep is not None and sep > tol),
            "interfered": [bool(d[k]["interferers"]) for k in ks],
            "interferers": {f"M{k}": d[k]["interferers"] for k in ks
                            if d[k]["interferers"]},
            "detected": [bool(d[k]["detected"]) for k in ks]})
    rep["labelled_families"] = fam_out
    rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
    for r in rows:
        r.pop("_noise_thr", None)
    rep["rows"] = rows

    os.makedirs(out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out, f"benchmark_{stamp}")
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, default=str)
    with open(base + ".csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["name", "formula", "mz", "detected", "ppm",
                "ppm_after_quadratic", "snr", "apex", "n_pixels_above_noise",
                "net_total_on_tissue", "tissue_pixel_fraction_positive", "supported",
                "on_off_ratio", "background_like", "pattern", "pattern_margin", "fwhm_ppm",
                "interferers"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "interferers": "; ".join(r["interferers"])})
    write_md(base + ".md", rep)
    try:
        write_png(base + "_ions.png", base + "_mask.png", rows, net, tissue,
                  acquired)
    except Exception as exc:  # pragma: no cover - plotting is optional
        log(f"PNG skipped: {exc}")
    return rep, base


def weak_line(det):
    """Compare the weak tier with the decoy expectation (no verdict if far apart)."""
    n = det["n_supported_not_detected"]
    exp = (det["est_false_detections_mass_and_pixels"]
           - det["est_false_detections_all_criteria"])
    if n <= 0:
        return "- Weak tier: no entry has mass + pixel support without prominence"
    if exp <= 0:
        verdict = "decoys predict none, so these may be real weak signals"
    elif n <= 1.5 * exp:
        verdict = ("not distinguishable from chance at this evidence level; "
                   "reported as not detected")
    else:
        verdict = (f"more than the {exp:.1f} expected by chance, so some are "
                   "probably real weak signals; inspect them")
    return (f"- Weak tier: {n} entries have mass + pixel support but "
            f"prominence below the cut-off; decoys predict about {exp:.1f} "
            f"chance entries at this tier: {verdict}")


def write_md(path, rep):
    d, det = rep["dataset"], rep["detection"]
    fmt = lambda v, f="{:.3g}": "n/a" if v is None else f.format(v)
    L = ["# Database benchmark", "",
         f"Run: {rep['run']}  ",
         f"Dataset: {d['n_spectra']} spectra, image {d['shape'][1]} x "
         f"{d['shape'][0]}, centroid mode: {d['centroid_mode']}, "
         f"normalization: {d['normalization']}, processing: {d['processing']}  ",
         f"Parameters: {rep['parameters']}", "",
         "All matches are putative (MSI level 3-4); m/z agreement with a "
         "database entry is not an identification.", "",
         "## Summary", "",
         f"- Database entries: {rep['database']['n_entries']} "
         f"({rep['database']['n_outside_acquired_range']} outside the "
         f"acquired range, {rep['database']['n_rows_skipped']} unreadable "
         "rows)",
         f"- Detected: **{det['n_detected']} / {det['n_tested']}** "
         f"({det['fraction']:.0%}); criterion: {det['criterion']}",
         f"- Target-decoy ({rep['decoys']['n_decoys']} decoys): "
         f"{rep['decoys']['pass_all_criteria']:.1%} of decoys pass all "
         f"criteria (about {det['est_false_detections_all_criteria']:.1f} "
         f"false detections expected among {det['n_tested']} entries); "
         f"mass + pixel evidence alone: {det['n_supported_mass_and_pixels']} "
         f"entries, decoy rate {rep['decoys']['pass_mass_and_pixels']:.1%} "
         f"(about {det['est_false_detections_mass_and_pixels']:.1f} "
         "expected false)",
         f"- Distinct peaks among the detected entries: "
         f"{det['n_distinct_peaks_detected']} (entries within 1 ppm share one "
         "peak and are not independent evidence)",
         weak_line(det),
         f"- of which without isobaric database neighbours (within 2 FWHM): "
         f"{det['n_detected_without_isobaric_neighbours']}; entries with "
         f"neighbours overall: {rep['database']['n_with_isobaric_neighbours']}",
         f"- Mass error of detected ions: median {fmt(det['median_ppm'])} ppm,"
         f" robust SD {fmt(det['mad_ppm'])} ppm",
         f"- Tissue mask: {rep['tissue_mask']['method']}; "
         f"{rep['tissue_mask']['tissue_pixels']} of "
         f"{rep['tissue_mask']['acquired_pixels']} acquired pixels "
         f"({rep['tissue_mask']['fraction']:.0%}) - CHECK the *_mask.png",
         f"- Spatial classes (thresholds tuned on simulated data only): "
         f"{rep['pattern_classes']}",
         f"- Entries with the same m/z within tolerance: "
         f"{rep['database']['same_mz_within_tol']}", ""]
    acc = rep["mass_accuracy"]
    L += ["## Mass accuracy versus m/z", ""]
    if "by_range" in acc:
        L += [f"{acc['n_used']} unambiguous prominent ions; robust SD "
              f"{acc['raw_robust_sd_ppm']:.2f} ppm raw -> "
              f"{acc['residual_robust_sd_ppm']:.2f} ppm after a quadratic "
              f"fit (coefficients {acc['quadratic_ppm_vs_mz']}). "
              + ("The fit reduces the scatter: a smooth recalibration "
                 "would help."
                 if acc['residual_robust_sd_ppm'] < 0.9 * acc[
                     'raw_robust_sd_ppm'] else
                 "The fit does NOT reduce the scatter: the error is not a "
                 "smooth function of m/z, so a polynomial recalibration "
                 "would not help; look at the per-range medians."), "",
              "| m/z range | n | median error (ppm) |", "|---|---|---|"]
        for k, v in acc["by_range"].items():
            L.append(f"| {k} | {v['n']} | {v['median_ppm']:.2f} |")
    else:
        L.append(f"Too few unambiguous ions ({acc['n_used']}) for a fit.")
    L.append("")
    if rep["labelled_families"]:
        L += ["## Labelled families (raw, not natural-abundance corrected)",
              "",
              "MID = share of the summed net signal of the listed "
              "isotopologues on tissue. D1/M0 natural = nH x 0.0115 %. The "
              "13C peak lies outside the window if the D-13C separation > "
              "tolerance. Interfered = another database entry within 2 FWHM.",
              "",
              "| family | MID | Mk/M0 observed | D1/M0 natural | D-13C ppm "
              "| interfered isotopologues |", "|---|---|---|---|---|---|"]
        for f in rep["labelled_families"]:
            L.append(
                f"| {f['family']} | "
                f"{', '.join(f'{x:.3f}' for x in f['mid_on_tissue'])} | "
                f"{', '.join(fmt(x, '{:.2g}') for x in f['Mk_over_M0_observed'])}"
                f" | {fmt(f['D1_over_M0_natural'], '{:.2g}')} | "
                f"{fmt(f['D_vs_13C_separation_ppm'], '{:.1f}')} | "
                f"{', '.join(f['interferers']) or 'none'} |")
        L.append("")
    miss = [r for r in rep["rows"] if not r["detected"]]
    L += ["## Not detected", "",
          "| name | m/z | apex ppm | prominence | pixels > noise | "
          "neighbours |", "|---|---|---|---|---|---|"]
    for r in miss:
        L.append(f"| {r['name']} | {r['mz']:.4f} | "
                 f"{fmt(r['ppm'], '{:.2f}')} | {fmt(r['snr'], '{:.1f}')} | "
                 f"{r.get('n_pixels_above_noise', 0)} | "
                 f"{'; '.join(r['interferers']) or '-'} |")
    L += ["", "## Detected with isobaric neighbours (not separable by m/z)",
          "", "| name | m/z | ppm | neighbours |", "|---|---|---|---|"]
    for r in rep["rows"]:
        if r["detected"] and r["interferers"]:
            L.append(f"| {r['name']} | {r['mz']:.4f} | {r['ppm']:.2f} | "
                     f"{'; '.join(r['interferers'])} |")
    bg = [r for r in rep["rows"] if r["detected"] and r.get("background_like")]
    L += ["", "## Detected but background-like (tissue / off-tissue < 3)", "",
          "Signal off tissue is within a factor 3 of on tissue: matrix, "
          "background or delocalised analyte; not tissue-specific "
          "evidence.", "",
          ", ".join(f"{r['name']} ({r['on_off_ratio']:.1f})" for r in bg)
          or "none"]
    L += ["", "## Detected (top 40 by net signal on tissue)", "",
          "| name | m/z | ppm | prominence | on/off | pattern |",
          "|---|---|---|---|---|---|"]
    top = sorted((r for r in rep["rows"] if r["detected"]),
                 key=lambda r: -r["net_total_on_tissue"])[:40]
    for r in top:
        L.append(f"| {r['name']} | {r['mz']:.4f} | {r['ppm']:.2f} | "
                 f"{r['snr']:.1f} | {r['on_off_ratio']:.2g} | "
                 f"{r.get('pattern', '')} |")
    L += ["", f"Elapsed {rep['elapsed_s']} s. Full table: the .csv next to "
              "this file."]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_png(path_ions, path_mask, rows, net, tissue, acquired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # mask: 0 not acquired (light), 1 acquired off-tissue (grey),
    # 2 tissue (dark green) - editable: save a white-on-black copy for
    # --roi-mask
    code = np.zeros(acquired.shape)
    code[acquired] = 1
    code[tissue] = 2
    fig, ax = plt.subplots(figsize=(5, 6), constrained_layout=True)
    ax.imshow(code, cmap=ListedColormap(["#ffffff", "#bbbbbb", "#1b7837"]),
              vmin=0, vmax=2, interpolation="nearest")
    ax.set_title("tissue mask: green = tissue, grey = acquired off-tissue")
    ax.axis("off")
    fig.savefig(path_mask, dpi=110)
    plt.close(fig)
    import matplotlib.image as mpimg
    mpimg.imsave(path_mask.replace("_mask.png", "_roi_for_editing.png"),
                 tissue.astype(float), cmap="gray", vmin=0, vmax=1)

    idx = [i for i in np.argsort([-r["net_total_on_tissue"] for r in rows])
           if rows[i]["detected"]][:12]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), constrained_layout=True)
    for ax, i in zip(axes.ravel(), idx):
        im = np.where(acquired, net[i], np.nan)
        ax.imshow(im, vmax=np.nanpercentile(im, 99.5), cmap="viridis")
        ax.set_title(f"{rows[i]['name'][:22]} {rows[i]['mz']:.4f}",
                     fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.savefig(path_ions, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("imzml")
    ap.add_argument("database", help=".csv or .xlsx (m/z, name, formula)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--tol", type=float, default=5.0, help="ppm")
    ap.add_argument("--snr", type=float, default=3.0,
                    help="minimum prominence of the apex over noise peaks")
    ap.add_argument("--sideband-ppm", type=float, default=30.0)
    ap.add_argument("--search-ppm", type=float, default=10.0)
    ap.add_argument("--rp", type=float, default=120000.0,
                    help="resolving power at m/z 200 (isobar flag)")
    ap.add_argument("--min-pixels", type=int, default=100)
    ap.add_argument("--roi-mask", default=None,
                    help=".npy / .png tissue mask (white = tissue)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep, base = run(a.imzml, a.database, a.out, a.tol, a.snr, a.sideband_ppm,
                    a.search_ppm, a.seed, a.rp, a.min_pixels, a.roi_mask)
    print(f"\nWrote {base}.md / .json / .csv / _ions.png / _mask.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
