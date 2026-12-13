"""Duplicates, isomers and isobars in a list of target ions (headless).

An ion image at m/z = x cannot tell apart species whose m/z lies within the
mass resolution of x. This module flags, for every target:

* ``duplicate``: another entry with the same m/z within the tolerance and the
  same name or formula (the same ion listed twice, e.g. a labelled-series
  ``_M0`` and its parent)
* ``isomer``: same m/z within the tolerance and the same formula, different
  name (MS1 cannot separate them)
* ``isobar``: a different entry within ``2 x FWHM`` (resolving power given at
  m/z 200, Orbitrap-like 1/sqrt(m/z) scaling; when unknown, ``2 x tol``)

Flags are about the *database list*; an ion image of a flagged target is a
sum over all of these species.
"""
from typing import List, Optional, Sequence

import numpy as np


def fwhm_ppm(mz, rp200):
    """FWHM in ppm for R(m) = R200 * sqrt(200 / m)."""
    return 1e6 / (rp200 * np.sqrt(200.0 / np.asarray(mz, dtype=float)))


def find_interferences(mzs: Sequence[float],
                       names: Optional[Sequence[str]] = None,
                       formulas: Optional[Sequence[str]] = None,
                       tol_ppm: float = 5.0,
                       rp200: Optional[float] = None) -> List[dict]:
    """
    Per-target interference report.

    Parameters
    ----------
    mzs : sequence of float
    names, formulas : sequences of str, optional
        same length as ``mzs``
    tol_ppm : float
        extraction tolerance (ppm)
    rp200 : float, optional
        resolving power at m/z 200; ``None`` = unknown (isobars within
        ``2 x tol_ppm`` only)

    Returns
    -------
    list of dict with ``kind`` ("", "duplicate", "isomer", "isobar", or
    combinations joined by "+"), ``neighbours`` (list of
    (index, delta_ppm, relation)) and ``text``.
    """
    mz = np.asarray(mzs, dtype=float)
    n = len(mz)
    names = list(names) if names is not None else [""] * n
    formulas = list(formulas) if formulas is not None else [""] * n
    order = np.argsort(mz)
    out = [{"kind": "", "neighbours": [], "text": ""} for _ in range(n)]
    for pos, i in enumerate(order):
        fw = float(fwhm_ppm(mz[i], rp200)) if rp200 else float(tol_ppm)
        reach = 2.0 * fw
        for j in order[pos + 1:]:
            d = (mz[j] - mz[i]) / mz[i] * 1e6
            if d > max(reach, 2.0 * (float(fwhm_ppm(mz[j], rp200))
                                     if rp200 else tol_ppm)):
                break
            same_formula = bool(formulas[i]) and formulas[i] == formulas[j]
            same_name = bool(names[i]) and names[i] == names[j]
            if abs(d) <= tol_ppm:
                rel = ("duplicate" if same_name or (
                    same_formula and not names[i] and not names[j])
                    else "isomer" if same_formula else "isobar")
            else:
                rel = "isobar"
            out[i]["neighbours"].append((int(j), float(d), rel))
            out[j]["neighbours"].append((int(i), float(-d), rel))
    for i, o in enumerate(out):
        kinds = sorted({r for _, _, r in o["neighbours"]},
                       key=["duplicate", "isomer", "isobar"].index)
        o["kind"] = "+".join(kinds)
        o["text"] = "; ".join(
            f"{rel} {names[j] or formulas[j] or mz[j]:} ({d:+.1f} ppm)"
            for j, d, rel in sorted(o["neighbours"], key=lambda t: abs(t[1])))
    return out
