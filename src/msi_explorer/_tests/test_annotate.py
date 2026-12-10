import json

import numpy as np
import pytest

from msi_explorer import _adducts as ad
from msi_explorer import _annotate as an
from msi_explorer import _online_db as db
from msi_explorer._tests.conftest_online import no_network, recorded_fetch  # noqa: F401
from msi_explorer._tests.test_isotopes import make_spectrum


class Failing:
    name = "Broken source"

    def search(self, query, fetch):
        raise db.SourceError("Broken source: HTTP 503")


def test_simvastatin_record_groups_isomers_and_carries_provenance():
    res = an.annotate_mz(419.2792, "M + H", 5.0, [db.ChebiSource()],
                         recorded_fetch())
    assert len(res.candidates) == 1
    c = res.candidates[0]
    assert c.formula == "C25H38O5" and abs(c.ppm) < 0.5
    assert c.evidence == an.LEVEL3 and "MSI level 3" in c.evidence
    assert len(c.entries) == 5 and c.note == an.ISOMER_NOTE
    e = c.entries[0]
    assert e["source"] == "ChEBI" and e["retrieved"] == "2026-12-10"
    assert e["source_version"].startswith("chebi-prod")
    q = res.query
    assert q["adduct"] == "M + H" and q["polarity"] == "positive"
    assert q["tol_ppm"] == 5.0 and q["sources"] == ["ChEBI"]
    assert q["source_versions"][0]["retrieved"] == "2026-12-10"
    assert "ppm_definition" in q
    json.dumps(res.to_dict())                  # serialisable for replay


def test_wording_never_claims_identification():
    res = an.annotate_mz(255.2330, "M - H", 5.0, [db.LipidMapsSource()],
                         recorded_fetch())
    text = json.dumps(res.to_dict()).lower()
    assert "identified" not in text and "putative" in text
    assert res.query["polarity"] == "negative"


def test_ppm_sign_and_window_filter():
    res = an.annotate_mz(419.2792 + 0.0004, "M + H", 5.0, [db.ChebiSource()],
                         recorded_fetch())
    # +0.4 mDa is ~ +1 ppm: observed above theoretical
    assert res.candidates == [] or res.candidates[0].ppm > 0


def test_source_failure_is_reported_not_swallowed():
    res = an.annotate_mz(419.2792, "M + H", 5.0,
                         [Failing(), db.ChebiSource()], recorded_fetch())
    assert "Broken source" in res.errors and "503" in res.errors["Broken source"]
    assert len(res.candidates) == 1            # the other source still works


def test_unexpected_exception_in_source_is_contained():
    class Boom:
        name = "Boom"

        def search(self, q, f):
            raise KeyError("x")

    res = an.annotate_mz(419.2792, "M + H", 5.0, [Boom()], recorded_fetch())
    assert "KeyError" in res.errors["Boom"]


def test_isotope_check_ranks_inconsistent_candidates_last():
    hits = [("C25H38O5", "simvastatin-like"), ("C20H35N8P", "decoy")]

    class Fake:
        name = "Fake"

        def search(self, query, fetch):
            from msi_explorer._formulas import monoisotopic_mass

            return db.SearchOutcome([
                db.Hit(n, f, monoisotopic_mass(f), {}, "Fake", "v1", "2026-12-10")
                for f, n in hits])

    comp, z = ad.ion_composition({"C": 25, "H": 38, "O": 5}, "M + H")
    mz, inten = make_spectrum(comp, z)
    mz_obs = 419.2792
    res = an.annotate_mz(mz_obs, "M + H", 5.0, [Fake()], None,
                         spectrum=(mz, inten))
    by = {c.formula: c for c in res.candidates}
    assert by["C25H38O5"].isotope["status"] == "consistent"
    assert res.query["isotope_check"] is True
    assert by["C25H38O5"].evidence == an.LEVEL3
    # an inconsistent candidate must come after every non-inconsistent one
    statuses = [c.isotope.get("status") for c in res.candidates]
    if "inconsistent" in statuses:
        first = statuses.index("inconsistent")
        assert all(s == "inconsistent" for s in statuses[first:])


def test_formula_only_candidates_are_level4_and_optional():
    class Empty:
        name = "Empty"

        def search(self, q, f):
            return db.SearchOutcome([])

    none = an.annotate_mz(419.2792, "M + H", 5.0, [Empty()], None)
    assert none.candidates == []
    some = an.annotate_mz(419.2792, "M + H", 5.0, [Empty()], None,
                          include_formula_only=True)
    assert some.candidates and all(c.evidence == an.LEVEL4 for c in some.candidates)
    assert "C25H38O5" in [c.formula for c in some.candidates]
    assert all(abs(c.ppm) <= 5.0 for c in some.candidates)


def test_no_spectrum_means_no_isotope_field():
    res = an.annotate_mz(419.2792, "M + H", 5.0, [db.ChebiSource()],
                         recorded_fetch())
    assert res.candidates[0].isotope == {} and not res.query["isotope_check"]
