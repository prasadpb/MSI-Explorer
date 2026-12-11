"""Tools the agent may call: thin, validated wrappers over existing code.

Every tool takes the session and *resolved* arguments (defaults filled, so a
log entry replays exactly) and returns a JSON-able summary built from
whitelisted fields. Full results (images, label maps, correlation matrices)
stay in the session and are referred to by id; the model never receives
them. Tools cannot modify the dataset and none accepts a file path.
"""
import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .. import _annotate as an
from .. import _online_db as db
from .. import _patterns as pt
from .. import _segmentation as seg
from .._adducts import NEGATIVE, POSITIVE
from .._plot_utils import in_range, ppm_to_da
from .._summary import dataset_summary as _dataset_summary
from .._isobars import find_interferences
from .._targeted import batch_ion_images, mass_error_map, rank_targets
from .privacy import sanitize

ADDUCTS = sorted(set(POSITIVE) | set(NEGATIVE))
MAX_TARGETS = 200
MAX_PATTERN_IONS = 60
PATTERN_CAVEAT = ("Pattern classes are descriptive; the default thresholds "
                  "were set on simulated data only and have not been "
                  "calibrated on real tissue.")
PUTATIVE = ("Annotations from m/z alone are putative (MSI level 3-4): "
            "isomers and isobars share an m/z; confirmation needs MS/MS, "
            "a standard or retention time.")


class ToolError(Exception):
    """Invalid request; the message goes back to the model."""


# ----------------------------------------------------------------------
# argument validation
def _coerce(name, v, spec):
    if v is None and "default" in spec and spec["default"] is None:
        return None
    t = spec.get("type")
    if t in ("integer", "number"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ToolError(f"{name!r} must be a number")
        if isinstance(v, float) and not math.isfinite(v):
            raise ToolError(f"{name!r} must be finite")
        if t == "integer":
            if float(v) != int(v):
                raise ToolError(f"{name!r} must be an integer")
            v = int(v)
        else:
            v = float(v)
        if "minimum" in spec and v < spec["minimum"]:
            raise ToolError(f"{name!r} must be >= {spec['minimum']}")
        if "maximum" in spec and v > spec["maximum"]:
            raise ToolError(f"{name!r} must be <= {spec['maximum']}")
    elif t == "string":
        if not isinstance(v, str):
            raise ToolError(f"{name!r} must be a string")
    elif t == "boolean":
        if not isinstance(v, bool):
            raise ToolError(f"{name!r} must be true or false")
    elif t == "array":
        if not isinstance(v, (list, tuple)):
            raise ToolError(f"{name!r} must be a list")
        if len(v) < spec.get("minItems", 0):
            raise ToolError(f"{name!r} needs at least {spec['minItems']} "
                            "items")
        if len(v) > spec.get("maxItems", 10 ** 9):
            raise ToolError(f"{name!r} allows at most {spec['maxItems']} "
                            "items")
        v = [_coerce(f"{name}[{i}]", x, spec.get("items", {}))
             for i, x in enumerate(v)]
    if "enum" in spec and v not in spec["enum"]:
        raise ToolError(f"{name!r} must be one of {spec['enum']}")
    return v


def resolve_args(schema, args):
    props = schema.get("properties", {})
    args = dict(args or {})
    extra = sorted(set(args) - set(props))
    if extra:
        raise ToolError(f"unknown argument(s): {extra}")
    out = {}
    for name, spec in props.items():
        if name in args:
            out[name] = _coerce(name, args[name], spec)
        elif "default" in spec:
            out[name] = spec["default"]
        elif name in schema.get("required", []):
            raise ToolError(f"missing required argument {name!r}")
    return out


# ----------------------------------------------------------------------
# helpers shared by tools
def _processing(session):
    ms = session.ms
    steps = [dict(e) for e in getattr(ms, "processing_log", [])]
    names = [e["step"] + (f" ({e['method']})" if "method" in e else "")
             for e in steps]
    return {
        "order_of_operations": " -> ".join(names) if names else
        "none (acquired spectra)",
        "steps": steps,
        "normalization": ms.norm_type,
        "centroided": bool(ms.is_centroid),
        "n_unnormalizable_spectra": int(ms.n_unnormalizable),
    }


def _ppm_or_da(unit, tol):
    return {"unit": unit, "tolerance": tol,
            "note": ("tolerance in ppm" if unit == "ppm" else
                     "tolerance in Da (use only for low-resolution data)")}


def _num(x):
    return None if x is None else float(x)


def _drop_private(d):
    return {k: v for k, v in d.items()
            if not any(s in k.lower() for s in ("file", "path", "name"))}


# ----------------------------------------------------------------------
# tools
def t_dataset_summary(session, a):
    s = _drop_private(_dataset_summary(session.ms))
    return {"dataset": s, "processing": _processing(session),
            "pre_processing_note": "The agent cannot change pre-processing; "
                                   "use the Pre-processing panel."}


def t_processing_state(session, a):
    out = _processing(session)
    out["acquired_mz_range"] = session.mz_range
    out["n_spectra"] = len(session.spectra)
    out["intensity_dtype"] = str(session.spectra.inten.dtype)
    return out


def t_ion_image_stats(session, a):
    mz, tol, unit = a["mz"], a["tolerance"], a["unit"]
    out = {"mz": mz, **_ppm_or_da(unit, tol),
           "processing": _processing(session)["order_of_operations"],
           "normalization": session.ms.norm_type}
    if not in_range(mz, session.mz_range):
        out.update({"inside_acquired_range": False,
                    "acquired_mz_range": session.mz_range,
                    "note": "m/z outside the acquired range; no image."})
        return out
    img = batch_ion_images(session.spectra, session.coordinates, [mz], tol,
                           unit, session.shape)[0]
    mask = session.pixel_mask()
    v = img[mask]
    nz = v[v > 0]
    da = ppm_to_da(mz, tol) if unit == "ppm" else tol
    out.update({
        "inside_acquired_range": True,
        "window_da": [mz - da, mz + da],
        "pixel_mask": f"{int(mask.sum())} acquired pixels",
        "total_intensity": float(v.sum()), "max": float(v.max()),
        "mean": float(v.mean()),
        "coverage": float((v > 0).mean()),
        "median_nonzero": float(np.median(nz)) if nz.size else 0.0,
    })
    return out


def t_targeted_extract(session, a):
    unit, tol = a["unit"], a["tolerance"]
    rng = session.mz_range
    mzs = [m for m in a["mz_values"] if in_range(m, rng)]
    skipped = [m for m in a["mz_values"] if not in_range(m, rng)]
    if not mzs:
        raise ToolError("none of the m/z values lies in the acquired range "
                        f"{rng}")
    images = batch_ion_images(session.spectra, session.coordinates, mzs, tol,
                              unit, session.shape)
    _, _, total, coverage = rank_targets(images, by="total", top_n=0)
    order = np.argsort(-total, kind="stable")
    rows = [{"mz": float(mzs[i]), "total_intensity": float(total[i]),
             "coverage": float(coverage[i]),
             "max": float(images[i].max())} for i in order[:50]]
    summary = {
        "n_images": len(mzs), "rows_shown": len(rows),
        "rows_sorted_by": "total_intensity (descending)",
        "skipped_outside_acquired_range": skipped,
        "acquired_mz_range": rng,
        **_ppm_or_da(unit, tol), "rows": rows,
        "processing": _processing(session)["order_of_operations"],
        "normalization": session.ms.norm_type,
        "pixel_mask": "all pixels; coverage = fraction of image pixels > 0",
    }
    obj = {"images": images, "mzs": [float(m) for m in mzs],
           "names": [f"{m:.4f}" for m in mzs], "total": total,
           "coverage": coverage}
    rid = session.add_result("targeted", obj, a, summary)
    summary["result_id"] = rid
    return summary


def t_mass_error(session, a):
    mz = a["mz"]
    if not in_range(mz, session.mz_range):
        raise ToolError("m/z outside the acquired range "
                        f"{session.mz_range}")
    res = mass_error_map(session.spectra, session.coordinates, mz,
                         a["search_ppm"], session.shape)
    out = dict(res["summary"])
    out.update({
        "processing": _processing(session)["order_of_operations"],
        "normalization": session.ms.norm_type,
        "caveat": "Per-pixel centroid error of the apex in the search "
                  "window; truncated and weak peaks are excluded and "
                  "counted. A shift may come from calibration, space "
                  "charge, an isobaric neighbour or sample height, not "
                  "from the ion identity. Values are relative to the "
                  "given theoretical m/z."})
    return out


def t_interferences(session, a):
    mzs = a["mz_values"]
    found = find_interferences(mzs, tol_ppm=a["tolerance_ppm"],
                               rp200=a.get("resolving_power_200"))
    rows = [{"mz": float(m), "kind": f["kind"],
             "neighbours": [{"mz": float(mzs[j]), "delta_ppm": round(d, 2),
                             "relation": rel}
                            for j, d, rel in f["neighbours"]]}
            for m, f in zip(mzs, found) if f["kind"]]
    return {"n_checked": len(mzs), "n_flagged": len(rows), "flagged": rows[:60],
            "tolerance_ppm": a["tolerance_ppm"],
            "resolving_power_at_200": a.get("resolving_power_200"),
            "note": "Species whose m/z lies within twice the FWHM (or "
                    "twice the tolerance if the resolving power is "
                    "unknown) are not separable by m/z; an ion image at a "
                    "flagged m/z is a sum over them."}


def _marker_rows(markers, per_segment=5, cap=60):
    out, seen = [], {}
    for m in markers:
        s = m["segment"]
        if seen.get(s, 0) >= per_segment:
            continue
        seen[s] = seen.get(s, 0) + 1
        out.append({k: m[k] for k in ("segment", "mz", "log2_fc",
                                      "coverage_in", "coverage_out",
                                      "n_pixels") if k in m})
    return out[:cap]


_SEG_META = ("method_label", "k", "seed", "bin_width", "unit",
             "normalization", "transform", "segment_sizes", "criterion",
             "criterion_name", "pixel_mask", "n_unassigned",
             "nmf_converged", "explained_variance_ratio", "note",
             "n_features", "n_valid_pixels", "n_empty_pixels", "mz_range")


def t_segment(session, a):
    res = seg.segment(
        session.spectra, session.coordinates, method=a["method"], k=a["k"],
        mz_range=None if a["mz_min"] is None else (a["mz_min"], a["mz_max"]),
        bin_width=a["bin_width"], unit=a["unit"],
        normalization=a["normalization"], transform=a["transform"],
        seed=a["seed"], shape=session.shape)
    meta = {k: res.metadata[k] for k in _SEG_META if k in res.metadata}
    summary = {"segmentation": meta, "markers": _marker_rows(res.markers),
               "markers_note": "marker m/z are bin centres ranked within "
                               "each segment; putative only",
               "processing": _processing(session)["order_of_operations"],
               "pre_normalization_of_spectra": session.ms.norm_type}
    rid = session.add_result("segmentation", res, a, summary)
    summary["result_id"] = rid
    return summary


def t_scan_k(session, a):
    out = seg.scan_k(
        session.spectra, session.coordinates, method=a["method"],
        ks=a["ks"],
        mz_range=None if a["mz_min"] is None else (a["mz_min"], a["mz_max"]),
        bin_width=a["bin_width"], unit=a["unit"],
        normalization=a["normalization"], transform=a["transform"],
        seed=a["seed"], shape=session.shape)
    crit = ("reconstruction error (lower = better fit; always falls with k, "
            "look for an elbow)" if a["method"] == "nmf" else
            "silhouette (higher = better separated)")
    return {"method": a["method"], "seed": a["seed"],
            "criterion": crit,
            "scores": [{"k": int(k), "criterion": _num(c)} for k, c in out],
            "note": "A heuristic aid, not a test; it does not prove that k "
                    "segments exist."}


_PATTERN_ROW = ("name", "mz", "pattern", "margin", "group", "coverage",
                "moran_i", "gini", "plane_r2", "edge_corr", "hot_share",
                "half_max_area", "segment_auc", "segment_share",
                "best_segment")


def t_spatial_patterns(session, a):
    tg = session.get(a["targeted_id"], "targeted").obj
    labels = None
    if a["segmentation_id"] is not None:
        labels = session.get(a["segmentation_id"], "segmentation").obj.labels
    keep, n_dropped, _, _ = rank_targets(tg["images"], by=a["rank_by"],
                                         top_n=a["top_n"])
    keep = [int(i) for i in keep]
    images = tg["images"][keep]
    names = [tg["names"][i] for i in keep]
    mzs = [tg["mzs"][i] for i in keep]
    mask = session.pixel_mask(labels)
    proc = _processing(session)["order_of_operations"]
    res = pt.analyze(
        images, names, mzs, mask, labels=labels,
        group_method=a["group_method"], k=a["n_groups"],
        corr_method=a["correlation"], seed=a["seed"],
        normalization=f"{proc}; images are window sums, not renormalized "
                      f"(normalization of spectra: {session.ms.norm_type})")
    meta = {k: res.metadata[k] for k in (
        "n_images", "pattern_counts", "thresholds", "class_rules", "mask",
        "segmentation_used", "clipping", "normalization", "group_method",
        "n_groups", "n_ungrouped", "correlation", "correlation_note", "seed",
        "note") if k in res.metadata}
    rows = [{k: r[k] for k in _PATTERN_ROW if k in r} for r in res.rows]
    summary = {"patterns": meta, "ions": rows, "n_ions_analyzed": len(rows),
               "n_ions_not_analyzed": int(n_dropped),
               "selection": f"top {a['top_n']} by {a['rank_by']}",
               "caveat": PATTERN_CAVEAT}
    rid = session.add_result("patterns", res, a, summary)
    summary["result_id"] = rid
    return summary


def t_colocalization(session, a):
    res = session.get(a["patterns_id"], "patterns").obj
    mzs = [r["mz"] for r in res.rows]
    d = [abs(m - a["mz"]) for m in mzs]
    j = int(np.argmin(d))
    if d[j] > 0.0005:
        raise ToolError(f"m/z {a['mz']} is not among the analyzed ions "
                        f"{[round(m, 4) for m in mzs]}")
    rows = pt.top_colocalized(j, res.corr, res.names, res.trend_corr,
                              n=a["n"], n_used=res.n_used)
    return {"reference_mz": mzs[j], "partners": rows,
            "correlation": res.metadata.get("correlation"),
            "mask": res.metadata.get("mask"),
            "normalization": res.metadata.get("normalization"),
            "note": res.metadata.get("correlation_note")}


def _sources(names):
    out, unavailable = [], []
    for n in names:
        if n == "chebi":
            out.append(db.ChebiSource())
        elif n == "lipidmaps":
            out.append(db.LipidMapsSource())
        elif n == "pubchem":
            out.append(db.PubChemSource())
        elif n == "local":
            src = db.LocalIndexSource()
            (out if src.available() else unavailable).append(
                src if src.available() else "local (no HMDB/LMDB index "
                                            "imported)")
    return out, unavailable


def t_annotate_mz(session, a):
    if not session.allow_online:
        raise ToolError("online database queries are switched off by the "
                        "user; ask them to tick 'Allow online database "
                        "queries'")
    srcs, unavailable = _sources(a["sources"])
    if not srcs:
        raise ToolError("no usable source selected; " + "; ".join(
            unavailable))
    fetch = session.fetch
    if fetch is None:
        fetch = db.HttpFetcher(cache=db.ResponseCache(db.default_cache_path()))
    spectrum = session.mean_spectrum() if a["isotope_check"] else None
    res = an.annotate_mz(a["mz"], a["adduct"], a["tolerance_ppm"], srcs,
                         fetch, spectrum=spectrum)
    d = res.to_dict()
    cands = []
    for c in d["candidates"][:20]:
        cands.append({
            "formula": c["formula"], "theoretical_mz": c["theoretical_mz"],
            "neutral_mass": c["neutral_mass"], "ppm": c["ppm"],
            "evidence": c["evidence"], "isotope": c["isotope"],
            "note": c["note"], "sources": c["sources"],
            "n_entries": len(c["entries"]),
            "entries": [{"name": e["name"], "ids": e["ids"],
                         "source": e["source"],
                         "source_version": e["source_version"],
                         "retrieved": e["retrieved"]}
                        for e in c["entries"][:5]]})
    summary = {"query": d["query"], "n_candidates": len(d["candidates"]),
               "candidates": cands, "source_errors": d["errors"],
               "notes": d["notes"], "sources_unavailable": unavailable,
               "evidence_statement": PUTATIVE,
               "isotope_check": "mean spectrum of all pixels"
               if a["isotope_check"] else "not requested"}
    rid = session.add_result("annotation", res, a, summary)
    summary["result_id"] = rid
    return summary


def t_top_peaks(session, a):
    """Most intense peaks of the mean spectrum (local maxima, separated)."""
    lo, hi = a["mz_min"], a["mz_max"]
    if (lo is None) != (hi is None):
        raise ToolError("give both mz_min and mz_max, or neither")
    if lo is not None and hi <= lo:
        raise ToolError("mz_max must be larger than mz_min")
    mz, mean = session.mean_spectrum()
    mz = np.asarray(mz, dtype=float)
    mean = np.asarray(mean, dtype=float)
    keep = np.ones(mz.size, bool) if lo is None else (mz >= lo) & (mz <= hi)
    mz, mean = mz[keep], mean[keep]
    if mz.size == 0:
        raise ToolError("no data in that m/z window")
    left = np.r_[-np.inf, mean[:-1]]
    right = np.r_[mean[1:], -np.inf]
    cand = np.flatnonzero((mean > left) & (mean >= right) & (mean > 0))
    cand = cand[np.argsort(-mean[cand], kind="stable")]
    picked = []
    for i in cand:
        if all(abs(mz[i] - mz[j]) / mz[j] * 1e6 >= a["min_separation_ppm"]
               for j in picked):
            picked.append(i)
            if len(picked) == a["n"]:
                break
    out = {"processing": _processing(session)["order_of_operations"],
           "normalization": session.ms.norm_type,
           "ranked_by": "mean intensity over all acquired pixels (zeros "
                        "count), current normalization",
           "n_pixels": int(len(session.spectra)),
           "centroided": bool(session.ms.is_centroid),
           "min_separation_ppm": a["min_separation_ppm"],
           "n_candidates_local_maxima": int(cand.size),
           "caveat": "Abundant ions are often matrix, background, in-source "
                     "fragments or adducts, and isotopologues of one "
                     "compound appear as separate peaks. Ranking by "
                     "abundance is not tissue-specific (no off-tissue "
                     "reference). Peak m/z is the spectrum axis value; "
                     "annotation from it is putative."}
    if not picked:
        out["peaks"] = []
        return out
    top = [mz[i] for i in picked]
    imgs = batch_ion_images(session.spectra, session.coordinates, top,
                            a["tolerance"], "ppm", session.shape)
    mask = session.pixel_mask()
    base = float(mean[picked[0]])
    out["coverage_window"] = _ppm_or_da("ppm", a["tolerance"])
    out["peaks"] = [{
        "rank": r + 1, "mz": float(mz[i]),
        "mean_intensity": float(mean[i]),
        "percent_of_base_peak": float(100.0 * mean[i] / base),
        "coverage": float((np.asarray(imgs[r])[mask] > 0).mean()),
    } for r, i in enumerate(picked)]
    return out


def t_list_results(session, a):
    return {"results": [{"id": r.id, "kind": r.kind, "parameters": r.params}
                        for r in session.results.values()]}


def t_describe_result(session, a):
    r = session.get(a["result_id"])
    return {"id": r.id, "kind": r.kind, "parameters": r.params,
            "summary": r.summary}


def t_ion_image_excerpt(session, a):
    if not session.allow_excerpts:
        raise ToolError("image excerpts are switched off by the user")
    r = session.get(a["result_id"], "targeted").obj
    idx = a["index"]
    if idx >= len(r["images"]):
        raise ToolError(f"index must be < {len(r['images'])}")
    img = np.asarray(r["images"][idx], dtype=float)
    size = a["size"]
    f = int(math.ceil(max(img.shape) / size))
    pad_y, pad_x = (-img.shape[0]) % f, (-img.shape[1]) % f
    padded = np.pad(img, ((0, pad_y), (0, pad_x)), constant_values=np.nan)
    blocks = padded.reshape(padded.shape[0] // f, f, padded.shape[1] // f, f)
    with np.errstate(all="ignore"):
        small = np.nanmean(blocks, axis=(1, 3))
    mx = float(np.nanmax(small)) if np.isfinite(small).any() else 0.0
    scaled = np.where(np.isfinite(small), small / mx if mx > 0 else 0.0, 0.0)
    preview = (f"A {scaled.shape[0]} x {scaled.shape[1]} block-averaged crop "
               f"of the ion image m/z {r['mzs'][idx]:.4f}, scaled 0-1 "
               f"(max {mx:.4g}) will be sent to the model.")
    if not session.approve(preview):
        raise ToolError("the user declined to send the image excerpt")
    return {"mz": r["mzs"][idx], "block_size_pixels": f,
            "scale_max": mx, "values_0_to_1": np.round(scaled, 2)}


# ----------------------------------------------------------------------
# registry
def _num_prop(desc, default=None, minimum=None, maximum=None):
    p = {"type": "number", "description": desc}
    if minimum is not None:
        p["minimum"] = minimum
    if maximum is not None:
        p["maximum"] = maximum
    if default is not None:
        p["default"] = default
    return p


_SEG_PROPS = {
    "method": {"type": "string", "enum": list(seg.METHOD_LABELS),
               "default": "pca_kmeans",
               "description": "pca_kmeans, spatial_ward or nmf"},
    "k": {"type": "integer", "minimum": 2, "maximum": 12, "default": 4,
          "description": "number of segments (NMF: components)"},
    "mz_min": {"type": "number", "default": None,
               "description": "lower m/z of the binned window (default: "
                              "acquired range)"},
    "mz_max": {"type": "number", "default": None,
               "description": "upper m/z (give both or neither)"},
    "bin_width": _num_prop("bin width", 0.1, 1e-4, 100.0),
    "unit": {"type": "string", "enum": ["Da", "ppm"], "default": "Da",
             "description": "unit of bin_width"},
    "normalization": {"type": "string", "enum": ["tic", "l2", "none"],
                      "default": "tic",
                      "description": "feature normalization before "
                                     "clustering"},
    "transform": {"type": "string", "enum": ["sqrt", "log1p", "none"],
                  "default": "sqrt"},
    "seed": {"type": "integer", "default": 0, "minimum": 0,
             "maximum": 2 ** 31 - 1, "description": "random seed"},
}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    func: object
    replayable: bool = True
    allow_array: bool = False


def _schema(props, required=()):
    return {"type": "object", "properties": props, "required": list(required)}


TOOLS = {t.name: t for t in [
    Tool("dataset_summary",
         "Metadata and spectrum statistics of the loaded dataset plus the "
         "pre-processing applied so far.", _schema({}), t_dataset_summary),
    Tool("processing_state",
         "Normalization, order of operations, centroiding, acquired m/z "
         "range of the data currently in use.", _schema({}),
         t_processing_state),
    Tool("top_peaks",
         "The most intense peaks of the mean spectrum (separated local "
         "maxima) with mean intensity, percent of base peak and pixel "
         "coverage. Use for 'what is the most abundant ion?'.",
         _schema({"n": {"type": "integer", "minimum": 1, "maximum": 50,
                        "default": 10},
                  "min_separation_ppm": _num_prop(
                      "minimum spacing between reported peaks", 20.0, 1.0,
                      5000.0),
                  "tolerance": _num_prop("ppm window for the coverage "
                                         "image", 5.0, 1e-4, 1000.0),
                  "mz_min": {"type": "number", "default": None,
                             "description": "optional lower m/z"},
                  "mz_max": {"type": "number", "default": None,
                             "description": "optional upper m/z (give both "
                                            "or neither)"}}), t_top_peaks),
    Tool("ion_image_stats",
         "Summary statistics (not the image) of one ion image: total, max, "
         "coverage. Tolerance is in ppm unless unit is Da.",
         _schema({"mz": _num_prop("m/z", minimum=1.0, maximum=20000.0),
                  "tolerance": _num_prop("window half-width", 5.0, 1e-4,
                                         1000.0),
                  "unit": {"type": "string", "enum": ["ppm", "Da"],
                           "default": "ppm"}}, ["mz"]), t_ion_image_stats),
    Tool("mass_error",
         "Per-pixel mass error of one ion (summary statistics, not the "
         "image): median, robust SD, 5-95 % range, trend vs intensity and "
         "position.",
         _schema({"mz": _num_prop("theoretical m/z", minimum=1.0,
                                  maximum=20000.0),
                  "search_ppm": _num_prop("half-width of the apex search "
                                          "window (ppm)", 10.0, 0.5,
                                          1000.0)}, ["mz"]), t_mass_error),
    Tool("interferences",
         "Which of the given m/z values have a neighbour that cannot be "
         "separated by m/z (duplicates, isobars) at the stated resolving "
         "power.",
         _schema({"mz_values": {"type": "array", "minItems": 1,
                                "maxItems": MAX_TARGETS,
                                "items": {"type": "number", "minimum": 1.0,
                                          "maximum": 20000.0}},
                  "tolerance_ppm": _num_prop("extraction tolerance", 5.0,
                                             0.1, 1000.0),
                  "resolving_power_200": _num_prop(
                      "resolving power at m/z 200 (omit if unknown)",
                      None, 100.0, 1e7)}, ["mz_values"]), t_interferences),
    Tool("targeted_extract",
         f"Extract ion images for up to {MAX_TARGETS} m/z values; stores "
         "them (result id) and returns per-ion totals and coverage.",
         _schema({"mz_values": {"type": "array", "minItems": 1,
                                "maxItems": MAX_TARGETS,
                                "items": {"type": "number", "minimum": 1.0,
                                          "maximum": 20000.0}},
                  "tolerance": _num_prop("window half-width", 5.0, 1e-4,
                                         1000.0),
                  "unit": {"type": "string", "enum": ["ppm", "Da"],
                           "default": "ppm"}}, ["mz_values"]),
         t_targeted_extract),
    Tool("segment",
         "Unsupervised segmentation of the pixels (PCA+k-means, "
         "spatially-aware Ward or NMF); returns segment sizes and marker "
         "m/z. Descriptive, data-driven partitions.",
         _schema(_SEG_PROPS), t_segment),
    Tool("scan_k",
         "Criterion for several k (silhouette or NMF error); a heuristic "
         "aid for choosing k.",
         _schema({**{k: v for k, v in _SEG_PROPS.items() if k != "k"},
                  "ks": {"type": "array", "minItems": 2, "maxItems": 10,
                         "default": [2, 3, 4, 5, 6],
                         "items": {"type": "integer", "minimum": 2,
                                   "maximum": 12}}}), t_scan_k),
    Tool("spatial_patterns",
         "Describe and classify the spatial pattern of stored ion images "
         "(rule-based classes, groups, co-localization matrices). Needs a "
         "targeted_extract result; an optional segmentation restricts the "
         "mask and enables segment descriptors.",
         _schema({"targeted_id": {"type": "string"},
                  "segmentation_id": {"type": "string", "default": None},
                  "top_n": {"type": "integer", "minimum": 3,
                            "maximum": MAX_PATTERN_IONS, "default": 40},
                  "rank_by": {"type": "string",
                              "enum": ["total", "coverage"],
                              "default": "total"},
                  "group_method": {"type": "string",
                                   "enum": ["correlation", "descriptor"],
                                   "default": "correlation"},
                  "n_groups": {"type": "integer", "minimum": 2,
                               "maximum": 8, "default": None},
                  "correlation": {"type": "string",
                                  "enum": ["pearson", "spearman"],
                                  "default": "pearson"},
                  "seed": {"type": "integer", "default": 0, "minimum": 0,
                           "maximum": 2 ** 31 - 1}}, ["targeted_id"]),
         t_spatial_patterns),
    Tool("colocalization",
         "Ions most correlated with one analyzed ion (raw and "
         "trend-corrected r, no p-values).",
         _schema({"patterns_id": {"type": "string"},
                  "mz": _num_prop("an m/z listed by spatial_patterns",
                                  minimum=1.0, maximum=20000.0),
                  "n": {"type": "integer", "minimum": 1, "maximum": 20,
                        "default": 10}}, ["patterns_id", "mz"]),
         t_colocalization),
    Tool("annotate_mz",
         "Search public databases for putative candidates of an observed "
         "m/z (sends only the mass, adduct and tolerance). Only if the user "
         "allowed online queries. Results are putative (MSI level 3-4).",
         _schema({"mz": _num_prop("observed ion m/z", minimum=1.0,
                                  maximum=20000.0),
                  "adduct": {"type": "string", "enum": ADDUCTS},
                  "tolerance_ppm": _num_prop("ppm", 5.0, 0.1, 50.0),
                  "sources": {"type": "array", "minItems": 1, "maxItems": 4,
                              "default": ["chebi", "lipidmaps"],
                              "items": {"type": "string",
                                        "enum": ["chebi", "lipidmaps",
                                                 "pubchem", "local"]}},
                  "isotope_check": {"type": "boolean", "default": True}},
                 ["mz", "adduct"]), t_annotate_mz, replayable=False),
    Tool("list_results", "Ids and parameters of results stored so far.",
         _schema({}), t_list_results),
    Tool("describe_result", "Summary of a stored result by id.",
         _schema({"result_id": {"type": "string"}}, ["result_id"]),
         t_describe_result),
    Tool("ion_image_excerpt",
         "A small block-averaged crop (max 32x32, scaled 0-1) of a stored "
         "ion image. Only if the user allowed excerpts and approves each "
         "one.",
         _schema({"result_id": {"type": "string"},
                  "index": {"type": "integer", "minimum": 0, "default": 0},
                  "size": {"type": "integer", "minimum": 4, "maximum": 32,
                           "default": 16}}, ["result_id"]),
         t_ion_image_excerpt, allow_array=True),
]}


def tool_specs():
    """Tool definitions in the Anthropic tool-use format."""
    return [{"name": t.name, "description": t.description,
             "input_schema": t.schema} for t in TOOLS.values()]


# ----------------------------------------------------------------------
VOLATILE = {"created", "retrieved", "result_id"}


def _strip(node):
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if k not in VOLATILE}
    if isinstance(node, list):
        return [_strip(v) for v in node]
    return node


def digest(result):
    text = json.dumps(_strip(result), sort_keys=True, separators=(",", ":"),
                      default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Outcome:
    tool: str
    args: dict
    result: dict
    error: bool
    replayable: bool
    digest: str
    extra: dict = field(default_factory=dict)


def run_tool(session, name, args):
    """Run one tool call; never raises. Result is sanitized."""
    tool = TOOLS.get(name)
    if tool is None:
        res = {"error": f"unknown tool {name!r}; available: "
                        f"{sorted(TOOLS)}"}
        return Outcome(name, dict(args or {}), res, True, False,
                       digest(res))
    try:
        resolved = resolve_args(tool.schema, args)
    except ToolError as exc:
        res = {"error": str(exc)}
        return Outcome(name, dict(args or {}), res, True, tool.replayable,
                       digest(res))
    try:
        res = tool.func(session, resolved)
        err = False
    except ToolError as exc:
        res, err = {"error": str(exc)}, True
    except Exception as exc:  # report to the model, never crash the loop
        res, err = {"error": f"{type(exc).__name__}: {exc}"}, True
    res = sanitize(res, allow_array=tool.allow_array)
    return Outcome(name, resolved, res, err, tool.replayable, digest(res))
