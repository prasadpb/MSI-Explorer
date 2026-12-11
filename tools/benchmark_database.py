"""Benchmark a curated ion database against one imzML dataset (headless).

    python tools/benchmark_database.py data.imzML database.xlsx
        [--out DIR] [--tol 5] [--snr 3] [--sideband-ppm 30] [--seed 0]

For every database entry (m/z, name, formula) the tool reports

* mean-spectrum evidence: apex within +/-``--search-ppm`` of the database m/z,
  signed mass error (ppm, intensity-weighted centroid of the apex region) and
  a local signal-to-noise ratio (apex - median) / (1.4826 MAD) in a
  +/-0.25 Da neighbourhood; ``detected`` = |error| <= tol and SNR >= snr
* image evidence: ion image in a +/-tol ppm window at the database m/z minus
  the mean of two side-band windows (+/- ``--sideband-ppm``), clipped at 0
  ("net image"); fraction of tissue pixels with net signal, on/off-tissue
  ratio
* spatial class of detected ions (`_patterns`, same thresholds as the GUI,
  tuned on simulated data only) on a tissue mask
* for labelled families (names ending ``_M<n>``): mass isotopologue
  distribution (MID) of net signal on tissue, observed M1/M0 versus the
  first-order natural-abundance expectation (NOT a correction), and the ppm
  distance between each D isotopologue and the 13C isotopologue of the same
  nominal mass (they must be resolved for the label to be read)

Tissue mask (heuristic, stated in the report): Otsu threshold of
log10(1 + summed net signal of detected ions); check the PNG.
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


def mean_spectrum_evidence(mz, mean, target, search_ppm, nb=0.25):
    """Apex, ppm error, SNR of the mean spectrum near ``target``."""
    d = target * search_ppm * 1e-6
    lo, hi = np.searchsorted(mz, [target - d, target + d])
    if hi - lo < 1:
        return dict(apex_mz=None, ppm=None, apex=0.0, snr=0.0)
    seg = mean[lo:hi]
    k = lo + int(np.argmax(seg))
    apex = float(mean[k])
    keep = np.arange(lo, hi)[mean[lo:hi] >= 0.5 * apex]
    w = mean[keep]
    cen = float(np.sum(mz[keep] * w) / np.sum(w))
    a, b = np.searchsorted(mz, [target - nb, target + nb])
    nbh = mean[a:b]
    med = float(np.median(nbh)) if nbh.size else 0.0
    mad = float(np.median(np.abs(nbh - med))) * 1.4826 if nbh.size else 0.0
    snr = (apex - med) / mad if mad > 0 else (np.inf if apex > med else 0.0)
    return dict(apex_mz=cen, ppm=(cen - target) / target * 1e6, apex=apex,
                snr=float(snr))


def natural_m1(formula):
    from msi_explorer._formulas import parse_formula
    c = parse_formula(formula)
    return sum(c.get(el, 0) * f for el, f in NAT.items())


def family(name):
    m = re.match(r"^(.*)_M(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def run(imzml, dbpath, out, tol=5.0, snr_min=3.0, sideband_ppm=30.0,
        search_ppm=10.0, seed=0, log=print):
    from msi_explorer import _patterns
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer._targeted import batch_ion_images
    from msi_explorer.llm.session import AnalysisSession

    rep = {"run": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "parameters": dict(tol_ppm=tol, snr_min=snr_min,
                              sideband_ppm=sideband_ppm,
                              search_ppm=search_ppm, seed=seed)}
    t0 = time.perf_counter()
    entries, skipped = read_db(dbpath)
    rep["database"] = {"n_entries": len(entries), "n_rows_skipped": len(skipped)}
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

    # duplicates / ambiguity in the database
    dups = []
    for i, a in enumerate(inside):
        for b in inside[i + 1:]:
            if abs(a[0] - b[0]) / a[0] * 1e6 <= tol:
                dups.append((a[1], b[1], round(a[0], 4)))
    rep["database"]["same_mz_within_tol"] = dups

    rows = []
    for mzt, name, formula in inside:
        r = {"mz": mzt, "name": name, "formula": formula}
        r.update(mean_spectrum_evidence(mz, mean, mzt, search_ppm))
        r["detected"] = bool(r["ppm"] is not None and abs(r["ppm"]) <= tol
                             and r["snr"] >= snr_min)
        rows.append(r)
    n_det = sum(r["detected"] for r in rows)
    ppms = np.array([r["ppm"] for r in rows if r["detected"]])
    rep["detection"] = {
        "n_tested": len(rows), "n_detected": n_det,
        "fraction": n_det / max(len(rows), 1),
        "median_ppm": float(np.median(ppms)) if ppms.size else None,
        "mad_ppm": float(1.4826 * np.median(np.abs(ppms - np.median(ppms))))
        if ppms.size else None,
        "criterion": f"|error| <= {tol} ppm and SNR >= {snr_min}"}
    log(f"detected {n_det}/{len(rows)}; median error "
        f"{rep['detection']['median_ppm']} ppm")

    # images: centre, lower and upper side band
    targets = np.array([r["mz"] for r in rows])
    offs = (1 - sideband_ppm * 1e-6, 1.0, 1 + sideband_ppm * 1e-6)
    stack = np.concatenate([batch_ion_images(spectra, coords, targets * o,
                                             tol, "ppm", shape)
                            for o in offs])
    n = len(rows)
    lower, centre, upper = stack[:n], stack[n:2 * n], stack[2 * n:]
    net = np.clip(centre - (lower + upper) / 2, 0, None)
    acquired = _patterns.tissue_mask(coords, shape)

    det_idx = [i for i, r in enumerate(rows) if r["detected"]]
    if len(det_idx) >= 3:
        score = np.log10(1 + net[det_idx].sum(axis=0))
        thr = otsu(score[acquired])
        tissue = acquired & (score > thr)
        # keep the larger of the two Otsu classes only if it is plausible
        frac = tissue.sum() / acquired.sum()
        rep["tissue_mask"] = {
            "method": "Otsu on log10(1 + summed net signal of detected "
                      "database ions), acquired pixels only",
            "tissue_pixels": int(tissue.sum()),
            "acquired_pixels": int(acquired.sum()), "fraction": float(frac)}
    else:
        tissue = acquired
        rep["tissue_mask"] = {"method": "all acquired pixels (too few "
                                        "detected ions for Otsu)",
                              "tissue_pixels": int(acquired.sum()),
                              "acquired_pixels": int(acquired.sum()),
                              "fraction": 1.0}
    off = acquired & ~tissue
    for i, r in enumerate(rows):
        im = net[i]
        r["net_total_on_tissue"] = float(im[tissue].sum())
        r["tissue_pixel_fraction_positive"] = float((im[tissue] > 0).mean())
        mon = float(im[tissue].mean())
        mof = float(im[off].mean()) if off.any() else float("nan")
        r["on_off_ratio"] = (mon / mof if mof > 0 else
                             (float("inf") if mon > 0 else float("nan")))

    # spatial classes of detected ions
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
        nat = natural_m1(d[0]["formula"])
        obs_m1 = (sig[1] / sig[0]) if len(ks) > 1 and sig[0] > 0 else None
        sep = []
        for k in ks[1:2]:
            dm = D_H * k           # D shift
            cm = C13_D * k         # 13C shift for same nominal mass
            sep.append(round((dm - cm) / d[0]["mz"] * 1e6, 1))
        fam_out.append({
            "family": f, "isotopologues": ks, "mid_on_tissue": mid.tolist(),
            "M1_over_M0_observed": obs_m1,
            "M1_over_M0_natural_first_order": nat,
            "excess_over_natural": None if obs_m1 is None
            else float(obs_m1 - nat),
            "D_vs_13C_M1_separation_ppm": sep[0] if sep else None,
            "detected": [bool(d[k]["detected"]) for k in ks]})
    rep["labelled_families"] = fam_out
    rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
    rep["rows"] = rows

    os.makedirs(out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out, f"benchmark_{stamp}")
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, default=str)
    with open(base + ".csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["name", "formula", "mz", "detected", "ppm", "snr", "apex",
                "net_total_on_tissue", "tissue_pixel_fraction_positive",
                "on_off_ratio", "pattern", "pattern_margin"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_md(base + ".md", rep)
    try:
        write_png(base + ".png", rows, net, tissue, acquired)
    except Exception as exc:  # pragma: no cover - plotting is optional
        log(f"PNG skipped: {exc}")
    return rep, base


def write_md(path, rep):
    d, det = rep["dataset"], rep["detection"]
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
         f"({det['fraction']:.0%}); criterion {det['criterion']}",
         f"- Mass error of detected ions: median {det['median_ppm']} ppm, "
         f"robust SD {det['mad_ppm']} ppm",
         f"- Tissue mask: {rep['tissue_mask']['method']}; "
         f"{rep['tissue_mask']['tissue_pixels']} of "
         f"{rep['tissue_mask']['acquired_pixels']} pixels "
         f"({rep['tissue_mask']['fraction']:.0%})",
         f"- Spatial classes (thresholds tuned on simulated data only): "
         f"{rep['pattern_classes']}",
         f"- Entries with the same m/z within tolerance: "
         f"{rep['database']['same_mz_within_tol']}", ""]
    if rep["labelled_families"]:
        L += ["## Labelled families (observed, not natural-abundance "
              "corrected)", "",
              "| family | isotopologues | MID on tissue | M1/M0 obs | M1/M0 "
              "natural (1st order) | excess | D vs 13C ppm |",
              "|---|---|---|---|---|---|---|"]
        for f in rep["labelled_families"]:
            fmt = lambda v: "n/a" if v is None else f"{v:.4g}"
            L.append(f"| {f['family']} | M{f['isotopologues'][0]}-M"
                     f"{f['isotopologues'][-1]} | "
                     f"{', '.join(f'{x:.3f}' for x in f['mid_on_tissue'])} | "
                     f"{fmt(f['M1_over_M0_observed'])} | "
                     f"{fmt(f['M1_over_M0_natural_first_order'])} | "
                     f"{fmt(f['excess_over_natural'])} | "
                     f"{fmt(f['D_vs_13C_M1_separation_ppm'])} |")
        L.append("")
    miss = [r for r in rep["rows"] if not r["detected"]]
    L += ["## Not detected", "", "| name | m/z | apex ppm | SNR |",
          "|---|---|---|---|"]
    for r in miss:
        L.append(f"| {r['name']} | {r['mz']:.4f} | "
                 f"{'n/a' if r['ppm'] is None else round(r['ppm'], 2)} | "
                 f"{round(r['snr'], 1)} |")
    L += ["", "## Detected (top 40 by net signal on tissue)", "",
          "| name | m/z | ppm | SNR | on/off | pattern |",
          "|---|---|---|---|---|---|"]
    top = sorted((r for r in rep["rows"] if r["detected"]),
                 key=lambda r: -r["net_total_on_tissue"])[:40]
    for r in top:
        L.append(f"| {r['name']} | {r['mz']:.4f} | {r['ppm']:.2f} | "
                 f"{r['snr']:.0f} | {r['on_off_ratio']:.2g} | "
                 f"{r.get('pattern', '')} |")
    L += ["", f"Elapsed {rep['elapsed_s']} s. Full table: the .csv next to "
              "this file."]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_png(path, rows, net, tissue, acquired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = [i for i in np.argsort([-r["net_total_on_tissue"] for r in rows])
           if rows[i]["detected"]][:11]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), constrained_layout=True)
    axes = axes.ravel()
    m = np.where(acquired, 1.0 + tissue, np.nan)
    axes[0].imshow(m, cmap="gray", vmin=0, vmax=2)
    axes[0].set_title("tissue mask (white)")
    for ax, i in zip(axes[1:], idx):
        im = np.where(acquired, net[i], np.nan)
        ax.imshow(im, vmax=np.nanpercentile(im, 99.5), cmap="viridis")
        ax.set_title(f"{rows[i]['name'][:22]} {rows[i]['mz']:.4f}",
                     fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("imzml")
    ap.add_argument("database", help=".csv or .xlsx (m/z, name, formula)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--snr", type=float, default=3.0)
    ap.add_argument("--sideband-ppm", type=float, default=30.0)
    ap.add_argument("--search-ppm", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep, base = run(a.imzml, a.database, a.out, a.tol, a.snr, a.sideband_ppm,
                    a.search_ppm, a.seed)
    print(f"\nWrote {base}.md / .json / .csv / .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
