#!/usr/bin/env python
"""Deuterium label enrichment corrected for natural abundance, using a control.

Inputs: a labelled and an unlabelled (control) imzML of the same tissue type
and a database whose labelled families are named ``<name>_M<k>`` (k = number of
D; the formula of each entry contains the D atoms).

Method (all per family, tissue level, ratios within one dataset only, so no
normalisation between the two acquisitions is needed):

1. Net signal of every isotopologue = centre window (+/- ``--tol`` ppm) minus
   the mean of two side-band windows (+/- ``--sideband-ppm``), summed over the
   tissue pixels of that dataset. Pixels counted as signal: > 3 SD above the
   side bands (noise from lower - upper side band).
2. Natural pattern r_k = Mk / M0 of the control (empirical). If the control does
   not detect isotopologue k, the theoretical binomial pattern is used,
   r_k = C(nH, k) (p / (1 - p))^k with p = 0.0115 % and nH = H + D of M0.
3. If the control ratio exceeds ``--interference-ratio`` times the theoretical
   value (and 0.001), the m/z window holds an isobaric background that does not
   scale with M0; that isotopologue is EXCLUDED from the family (not corrected),
   and the report says so.
4. Correction by forward substitution (M0 is unaffected by natural D):
   true_k = obs_k - sum_{j<k} true_j * r_(k-j), clipped at 0 (clipping counted).
5. Fraction labelled = 1 - true_0 / sum(true); mean D per molecule =
   sum(k * true_k) / sum(true). 95 % intervals: bootstrap over tissue pixels
   (pixels are spatially correlated, so the interval is a lower bound).

Not corrected: tracer purity, 13C (outside the +/- tol window if the D-13C
separation exceeds the tolerance; the report gives the separation), label
loss/exchange, isotope effects in ionisation, different ion suppression of
the two samples (ratios are within-sample). Enrichment here is the observed
share of deuterated molecules among the listed isotopologues, not flux.
"""
import argparse
import datetime
import importlib.util
import json
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
P_D = 0.000115


def _bd():
    spec = importlib.util.spec_from_file_location(
        "benchmark_database", os.path.join(HERE, "benchmark_database.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def natural_ratios(n_h, kmax):
    """Binomial P(k extra D) / P(0) for ``n_h`` hydrogens, k = 0..kmax."""
    q = P_D / (1 - P_D)
    return np.array([comb(n_h, k) * q ** k for k in range(kmax + 1)])


def correct(obs, r):
    """Forward substitution; returns (true, n_clipped).

    ``obs[k]`` observed signal of isotopologue k, ``r[k]`` natural Mk/M0 ratio
    (r[0] = 1). Negative results are clipped to 0 and counted.
    """
    obs = np.asarray(obs, float)
    true = np.zeros_like(obs)
    clipped = 0
    for k in range(len(obs)):
        v = obs[k] - sum(true[j] * r[k - j] for j in range(k))
        if v < 0:
            clipped += 1
            v = 0.0
        true[k] = v
    return true, clipped


def _summaries(true, ks):
    tot = true.sum()
    if tot <= 0:
        return None, None
    return float(1 - true[0] / tot), float((np.asarray(ks) * true).sum() / tot)


def net_images(sess, targets, tol, sideband_ppm):
    """(diff, threshold per target, acquired mask); see benchmark_database."""
    from msi_explorer import _patterns
    from msi_explorer._targeted import batch_ion_images
    t = np.asarray(targets, float)
    offs = (1 - sideband_ppm * 1e-6, 1.0, 1 + sideband_ppm * 1e-6)
    st = np.concatenate([batch_ion_images(sess.spectra, sess.coordinates,
                                          t * o, tol, "ppm", sess.shape)
                         for o in offs])
    n = len(t)
    lower, centre, upper = st[:n], st[n:2 * n], st[2 * n:]
    acq = _patterns.tissue_mask(sess.coordinates, sess.shape)
    diff = centre - (lower + upper) / 2
    thr = np.zeros(n)
    for i in range(n):
        ds = (lower[i] - upper[i])[acq]
        sig = 1.4826 * np.median(np.abs(ds - np.median(ds))) / np.sqrt(2)
        thr[i] = 3 * sig * np.sqrt(1.5) if sig > 0 else 0.0
    return diff, thr, acq


def build_families(entries, bd):
    """{family: [(k, mz, formula, name), ...]} for names ``<f>_M<k>``."""
    from msi_explorer._formulas import parse_formula
    fam = {}
    for mz, name, formula in entries:
        f, k = bd.family(name)
        if f is None:
            continue
        d = parse_formula(formula).get("D", 0)
        fam.setdefault(f, []).append((k, mz, formula, name, d))
    out, notes = {}, []
    for f, items in fam.items():
        items.sort()
        if items[0][0] != 0:
            notes.append(f"{f}: no _M0 entry, skipped")
            continue
        for k, mz, formula, name, d in items:
            if d != k:
                notes.append(f"{name}: formula has {d} D, name says M{k}")
        out[f] = [(k, mz, formula, name) for k, mz, formula, name, d in items]
    return out, notes


def tissue_mask(diff, thr, acq, m0_idx, roi=None):
    if roi is not None:
        return roi & acq
    hits = sum((diff[i] > thr[i]).astype(int) for i in m0_idx)
    return (hits >= min(2, len(m0_idx))) & acq


def analyse(lab, ctl, families, tol, sideband_ppm, min_pixels, factor,
            n_boot, seed, roi_lab=None, roi_ctl=None, bd=None, log=print):
    targets, index = [], {}
    for f, items in families.items():
        for k, mz, _formula, name in items:
            index[name] = len(targets)
            targets.append(mz)
    d_l, t_l, a_l = net_images(lab, targets, tol, sideband_ppm)
    d_c, t_c, a_c = net_images(ctl, targets, tol, sideband_ppm)
    m0 = [index[items[0][3]] for items in families.values()]
    mask_l = tissue_mask(d_l, t_l, a_l, m0, roi_lab)
    mask_c = tissue_mask(d_c, t_c, a_c, m0, roi_ctl)
    log(f"tissue pixels: labelled {int(mask_l.sum())}, control "
        f"{int(mask_c.sum())}")
    rng = np.random.default_rng(seed)
    out, maps = [], {}
    from msi_explorer._formulas import parse_formula
    for f, items in families.items():
        ks = [k for k, *_ in items]
        kmax = max(ks)
        idx = [index[n] for *_x, n in items]
        n_h = sum(parse_formula(items[0][2]).get(e, 0) for e in ("H", "D"))
        r_th = natural_ratios(n_h, kmax)
        pl = np.array([d_l[i][mask_l] for i in idx])       # (K, n_pix)
        pc = np.array([d_c[i][mask_c] for i in idx])
        Sl, Sc = np.clip(pl.sum(1), 0, None), np.clip(pc.sum(1), 0, None)
        npix_l = [int((d_l[i][mask_l] > t_l[i]).sum()) for i in idx]
        npix_c = [int((d_c[i][mask_c] > t_c[i]).sum()) for i in idx]
        rows, r_use, status = [], np.ones(len(ks)), []
        ctl_ok = Sc[0] > 0 and npix_c[0] >= min_pixels
        for j, k in enumerate(ks):
            st = "used"
            if j == 0:
                rows.append(dict(k=k, name=items[j][3], r_theory=1.0,
                                 r_control=1.0, r_used=1.0, status=st))
                status.append(st)
                continue
            r_c = float(Sc[j] / Sc[0]) if ctl_ok else None
            meas = ctl_ok and npix_c[j] >= min_pixels
            if meas and r_c > max(factor * r_th[k] if k < len(r_th) else 0,
                                  0.001):
                st = "excluded: control shows signal here (isobaric " \
                     "background)"
                r_use[j] = r_th[k]
            elif meas:
                r_use[j] = r_c
                st = "used (control ratio)"
            else:
                r_use[j] = r_th[k]
                st = "used (theoretical ratio" + (
                    "" if ctl_ok else "; control M0 not detected") + ")"
            if npix_l[j] < min_pixels and not st.startswith("excluded"):
                st += "; below pixel threshold in labelled"
            rows.append(dict(k=k, name=items[j][3], r_theory=float(r_th[k]),
                             r_control=r_c, r_used=float(r_use[j]),
                             status=st))
            status.append(st)
        use = np.array([not s.startswith("excluded") and
                        (j == 0 or npix_l[j] >= min_pixels)
                        for j, s in enumerate(status)])
        if Sl[0] <= 0 or npix_l[0] < min_pixels:
            out.append(dict(family=f, skipped="M0 not detected in labelled"))
            continue
        obs = np.where(use, Sl, 0.0)
        true, nclip = correct(obs, r_use)
        raw_frac, raw_d = _summaries(obs, ks)
        cor_frac, cor_d = _summaries(true, ks)
        boots = []
        for _ in range(n_boot):
            il = rng.integers(0, pl.shape[1], pl.shape[1])
            ic = rng.integers(0, pc.shape[1], pc.shape[1])
            L = np.where(use, np.clip(pl[:, il].sum(1), 0, None), 0.0)
            if ctl_ok:
                C = np.clip(pc[:, ic].sum(1), 0, None)
                r_b = r_use.copy()
                for j in range(1, len(ks)):
                    if status[j].startswith("used (control") and C[0] > 0:
                        r_b[j] = C[j] / C[0]
            else:
                r_b = r_use
            tb, _ = correct(L, r_b)
            fb, _ = _summaries(tb, ks)
            if fb is not None:
                boots.append(fb)
        ci = (float(np.percentile(boots, 2.5)),
              float(np.percentile(boots, 97.5))) if boots else (None, None)
        out.append(dict(
            family=f, n_h=n_h, isotopologues=rows,
            used=[int(k) for k, u in zip(ks, use) if u],
            raw_fraction_labelled=raw_frac, corrected_fraction_labelled=cor_frac,
            ci95=ci, raw_mean_d=raw_d, corrected_mean_d=cor_d,
            corrected_mid=[float(v / true.sum()) if true.sum() else 0.0
                           for v in true],
            n_clipped=nclip, n_boot=n_boot))
        # per-pixel map with the tissue-level ratios
        L = np.stack([np.clip(d_l[i], 0, None) for i in idx])
        tm = np.zeros_like(L)
        tm[0] = L[0] * use[0]
        for j in range(1, len(ks)):
            v = L[j] * use[j] - sum(tm[i] * r_use[j - i] for i in range(j))
            tm[j] = np.clip(v, 0, None)
        tot = tm.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = 1 - tm[0] / tot
        m[~(mask_l & (d_l[idx[0]] > t_l[idx[0]]) & (tot > 0))] = np.nan
        maps[f] = m
    return out, maps, dict(mask_lab=int(mask_l.sum()),
                           mask_ctl=int(mask_c.sum()))


def write_md(path, rep):
    P = rep["parameters"]
    L = ["# Label enrichment corrected for natural abundance", "",
         f"Run: {rep['run']}  ", f"Parameters: {P}", "",
         "Observation / interpretation: fractions are the share of deuterated "
         "molecules among the listed isotopologues of each family, after "
         "removing the natural-abundance pattern measured in the unlabelled "
         "control. They are not fluxes; limits at the end.", "",
         f"Tissue pixels: labelled {rep['tissue_pixels']['mask_lab']}, "
         f"control {rep['tissue_pixels']['mask_ctl']}", "",
         "## Families", "",
         "| family | isotopologues used | raw labelled | corrected labelled "
         "(95% CI) | mean D / molecule | clipped |", "|---|---|---|---|---|---|"]
    f2 = lambda v: "-" if v is None else f"{100 * v:.2f}%"
    for r in rep["families"]:
        if "skipped" in r:
            L.append(f"| {r['family']} | skipped: {r['skipped']} | | | | |")
            continue
        ci = r["ci95"]
        L.append(f"| {r['family']} | M{', M'.join(map(str, r['used']))} | "
                 f"{f2(r['raw_fraction_labelled'])} | "
                 f"{f2(r['corrected_fraction_labelled'])} "
                 f"({f2(ci[0])}-{f2(ci[1])}) | "
                 f"{r['corrected_mean_d']:.4f} | {r['n_clipped']} |")
    L += ["", "## Isotopologues", "",
          "| isotopologue | natural r (theory) | natural r (control) | used | "
          "status |", "|---|---|---|---|---|"]
    for r in rep["families"]:
        if "skipped" in r:
            continue
        for x in r["isotopologues"]:
            rc = "-" if x["r_control"] is None else f"{x['r_control']:.5f}"
            L.append(f"| {x['name']} | {x['r_theory']:.5f} | {rc} | "
                     f"{x['r_used']:.5f} | {x['status']} |")
    L += ["", "## Limits", ""] + [f"- {x}" for x in rep["limits"]]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


LIMITS = [
    "tracer purity, label loss/exchange and isotope effects are not corrected",
    "13C is assumed outside the D window (D-13C separation > tolerance); "
    "check the benchmark report for the separation per ion",
    "the control must be the same tissue and matrix chemistry; differences "
    "in ion suppression between the two acquisitions cancel only in ratios "
    "within a sample",
    "excluded isotopologues (isobaric background in the control) are left "
    "out of the family sums; the corrected fraction then refers to the rest",
    "bootstrap intervals resample pixels (spatially correlated), so they "
    "understate the uncertainty; biological replicates are needed for "
    "inference",
]


def run(labelled, control, dbpath, out, tol=5.0, sideband_ppm=30.0,
        min_pixels=100, interference_ratio=3.0, n_boot=200, seed=0,
        roi_lab=None, roi_ctl=None, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from msi_explorer._maldi_ms_data import Maldi_MS
    from msi_explorer.llm.session import AnalysisSession

    for f in (labelled, control, dbpath):
        check_input_file(f)
    bd = _bd()
    entries, _ = bd.read_db(dbpath)
    families, notes = build_families(entries, bd)
    if not families:
        raise ValueError("no labelled families (names ending _M<k>) found")
    lab = AnalysisSession(Maldi_MS(labelled))
    ctl = AnalysisSession(Maldi_MS(control))
    rl = rc = None
    if roi_lab:
        rl = mpimg.imread(roi_lab)
        rl = (rl[..., 0] if rl.ndim == 3 else rl) > 0.5
    if roi_ctl:
        rc = mpimg.imread(roi_ctl)
        rc = (rc[..., 0] if rc.ndim == 3 else rc) > 0.5
    res, maps, tp = analyse(lab, ctl, families, tol, sideband_ppm,
                            min_pixels, interference_ratio, n_boot, seed, rl,
                            rc, bd, log)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out, f"enrichment_{stamp}")
    os.makedirs(out, exist_ok=True)
    rep = {"run": stamp, "tissue_pixels": tp, "families": res,
           "notes": notes, "limits": LIMITS,
           "parameters": dict(tol_ppm=tol, sideband_ppm=sideband_ppm,
                              min_pixels=min_pixels,
                              interference_ratio=interference_ratio,
                              n_boot=n_boot, seed=seed)}
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    write_md(base + ".md", rep)
    if maps:
        n = len(maps)
        fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.6),
                                 constrained_layout=True, squeeze=False)
        for ax, (f, m) in zip(axes[0], maps.items()):
            v = np.nanpercentile(m, 99) if np.isfinite(m).any() else 1
            im = ax.imshow(m, vmin=0, vmax=max(v, 1e-3), cmap="magma")
            ax.set_title(f"{f}\ncorrected labelled fraction", fontsize=8)
            ax.axis("off")
            fig.colorbar(im, ax=ax, shrink=0.6)
        fig.savefig(base + "_maps.png", dpi=110)
        plt.close(fig)
    log(f"wrote {base}.md")
    return rep, base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labelled")
    ap.add_argument("control")
    ap.add_argument("database")
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--sideband-ppm", type=float, default=30.0)
    ap.add_argument("--min-pixels", type=int, default=100)
    ap.add_argument("--interference-ratio", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--roi-labelled")
    ap.add_argument("--roi-control")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    run(a.labelled, a.control, a.database, a.out, a.tol, a.sideband_ppm,
        a.min_pixels, a.interference_ratio, a.boot, a.seed, a.roi_labelled,
        a.roi_control)


if __name__ == "__main__":
    main()
