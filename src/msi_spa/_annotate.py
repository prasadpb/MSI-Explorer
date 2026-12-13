"""Annotation of one observed m/z against several sources (headless).

Everything returned is a *putative* annotation (MSI level 3 when a database
entry matches the mass, level 4 for a formula without database entry). The
mass cannot separate isomers or isobars; isotope patterns can contradict a
candidate but never prove it.
"""
import datetime
from dataclasses import asdict, dataclass, field

import numpy as np

from ._adducts import ion_composition, mz_from_neutral, polarity_of
from ._formulas import enumerate_formulas, format_formula, monoisotopic_mass, parse_formula
from ._isotopes import isotope_check
from ._online_db import MassQuery, SourceError

LEVEL3 = "putative annotation (MSI level 3): database entry matches the mass"
LEVEL4 = "putative formula only (MSI level 4): no database entry"
ISOMER_NOTE = "isomers/isobars share this m/z; mass alone cannot separate them"


@dataclass
class Candidate:
    formula: str
    neutral_mass: float
    theoretical_mz: float
    ppm: float                      # (observed - theoretical) / theoretical
    entries: list                   # Hit dicts with this formula
    sources: list
    isotope: dict = field(default_factory=dict)
    evidence: str = LEVEL3
    note: str = ""


@dataclass
class AnnotationResult:
    query: dict
    candidates: list
    errors: dict                    # source -> message (never silent)
    notes: list
    created: str = ""

    def to_dict(self):
        return asdict(self)


def _iso_rank(c):
    return 1 if c.isotope.get("status") == "inconsistent" else 0


def annotate_mz(mz, adduct, tol_ppm, sources, fetch, spectrum=None,
                limits=None, include_formula_only=False, isotope_tol_ppm=None):
    """
    Search ``sources`` for candidates of an observed m/z.

    Parameters
    ----------
    mz : float
        observed ion m/z
    adduct : str
        e.g. "M + H" (determines polarity and neutral mass)
    tol_ppm : float
    sources : list of source objects with ``name`` and ``search(query, fetch)``
    fetch : callable(url, data=None) -> Response
    spectrum : (mz_array, intensity_array), optional
        spectrum for the isotope check (mean, ROI or pixel)
    limits : dict, optional
        element limits for formula enumeration (see enumerate_formulas)
    include_formula_only : bool
        also list enumerated formulas without any database entry (level 4)
    isotope_tol_ppm : float, optional
        window of the isotope check (default: tol_ppm)

    Returns
    -------
    AnnotationResult; candidates are grouped by formula and ordered by
    absolute ppm error, with isotope-inconsistent candidates last.
    """
    query = MassQuery(mz, adduct, tol_ppm, dict(limits or {}))
    neutral = query.neutral_mass
    errors, notes, hits = {}, [], []
    versions = {}
    for src in sources:
        try:
            outcome = src.search(query, fetch)
        except SourceError as err:
            errors[src.name] = str(err)
            continue
        except Exception as err:  # a source must never break the others
            errors[src.name] = f"{type(err).__name__}: {err}"
            continue
        hits += outcome.hits
        notes += outcome.notes
        for h in outcome.hits:
            versions[(h.source, h.source_version, h.retrieved)] = None
    by_formula = {}
    for h in hits:
        try:
            counts = parse_formula(h.formula) if h.formula else None
        except ValueError:
            counts = None
        mass = monoisotopic_mass(counts) if counts else h.neutral_mass
        key = format_formula(counts) if counts else f"(no formula) {mass:.4f}"
        by_formula.setdefault(key, {"mass": mass, "counts": counts,
                                    "hits": []})["hits"].append(h)
    if include_formula_only:
        for f, comp, _ in enumerate_formulas(neutral, tol_ppm, limits or None,
                                             max_results=10):
            by_formula.setdefault(f, {"mass": monoisotopic_mass(comp),
                                      "counts": comp, "hits": []})
    cands = []
    for key, g in by_formula.items():
        theo = mz_from_neutral(g["mass"], adduct)
        ppm = (mz - theo) / theo * 1e6
        if abs(ppm) > tol_ppm * 1.0001:
            continue
        c = Candidate(
            formula=key, neutral_mass=g["mass"], theoretical_mz=theo, ppm=ppm,
            entries=[h.to_dict() for h in g["hits"]],
            sources=sorted({h.source for h in g["hits"]}),
            evidence=LEVEL3 if g["hits"] else LEVEL4,
            note=ISOMER_NOTE if len({h.name for h in g["hits"]}) > 1 else "")
        if spectrum is not None and g["counts"]:
            try:
                comp, charge = ion_composition(g["counts"], adduct)
                c.isotope = isotope_check(
                    comp, charge, spectrum[0], spectrum[1],
                    isotope_tol_ppm or tol_ppm)
            except ValueError as err:
                c.isotope = {"status": "not assessable", "reason": str(err),
                             "peaks": []}
        cands.append(c)
    cands.sort(key=lambda c: (_iso_rank(c), abs(c.ppm)))
    record = {
        "mz": mz, "adduct": adduct, "polarity": polarity_of(adduct),
        "tol_ppm": tol_ppm, "neutral_mass": neutral,
        "element_limits": dict(limits or {}),
        "sources": [s.name for s in sources],
        "source_versions": [
            {"source": s, "version": v, "retrieved": r}
            for (s, v, r) in versions],
        "isotope_check": spectrum is not None,
        "ppm_definition": "(observed - theoretical) / theoretical * 1e6",
        "wording": "candidates are putative (MSI level 3-4), not identifications",
    }
    return AnnotationResult(record, cands, errors, notes,
                            datetime.date.today().isoformat())
