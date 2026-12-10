import json
import os
import urllib.error

import pytest

from msi_explorer import _online_db as db
from msi_explorer._tests.conftest_online import no_network, recorded_fetch  # noqa: F401

Q_SIMVA = db.MassQuery(419.2792, "M + H", 5.0)


def test_chebi_parse_recorded_response():
    out = db.ChebiSource().search(Q_SIMVA, recorded_fetch())
    assert out.total == 5 and len(out.hits) == 5 and not out.truncated
    h = out.hits[0]
    assert h.source == "ChEBI" and h.formula == "C25H38O5"
    assert h.ids["ChEBI"].startswith("CHEBI:")
    assert h.source_version.startswith("chebi-prod-compounds")
    assert h.retrieved == "2026-12-10"
    assert "<" not in h.name
    assert abs(h.neutral_mass - 418.2719) < 0.01


def test_chebi_truncation_is_reported():
    q = db.MassQuery(179.0561, "M - H", 5.0)
    out = db.ChebiSource().search(q, recorded_fetch())
    assert len(out.hits) == 100 and out.total > 100 and out.truncated > 0
    assert any("not retrieved" in n for n in out.notes)


def test_lipidmaps_parse_recorded_response():
    q = db.MassQuery(255.2330, "M - H", 5.0)
    out = db.LipidMapsSource().search(q, recorded_fetch())
    assert len(out.hits) == 34
    assert {h.formula for h in out.hits} == {"C16H32O2"}
    assert out.hits[0].source == "LIPID MAPS"
    assert abs(out.hits[0].neutral_mass - 256.2402) < 1e-3


def test_lipidmaps_unsupported_adduct_is_explained():
    out = db.LipidMapsSource().search(db.MassQuery(300.0, "M + Cl", 5.0),
                                      lambda *a: 1 / 0)
    assert out.hits == [] and "not supported" in out.notes[0]


def test_parsers_reject_malformed_and_handle_empty():
    with pytest.raises(db.SourceError):
        db.parse_chebi("<html>oops</html>", "2026-01-01")
    with pytest.raises(db.SourceError):
        db.parse_lipidmaps("Service unavailable", "2026-01-01", "M + H")
    assert db.parse_lipidmaps("<pre>\n</pre>", "2026-01-01", "M + H") == []
    assert db.parse_chebi(json.dumps({"results": [], "total": 0}),
                          "2026-01-01")[0] == []
    with pytest.raises(db.SourceError):
        db.parse_pubchem_properties("{}", "2026-01-01")


# --- PubChem: responses written from the PUG REST documentation format
# (the live service refused this environment), so these test the parser and
# the polling logic, not the live service.
def pubchem_fetch(script):
    calls = []

    def fetch(url, data=None):
        calls.append(url)
        for needle, text in script:
            if needle in url:
                return db.Response(text, "2026-12-10")
        raise db.SourceError("unexpected url " + url)

    fetch.calls = calls
    return fetch


PROPS = {"PropertyTable": {"Properties": [
    {"CID": 1, "MolecularFormula": "C25H38O5", "MonoisotopicMass": "418.27192",
     "Title": "synthetic entry A", "InChIKey": "AAAAAAAAAAAAAA-AAAAAAAAAA-N"},
    {"CID": 2, "MolecularFormula": "C25H38O5", "MonoisotopicMass": 418.27192,
     "Title": "synthetic entry B"},
    {"CID": 3, "MolecularFormula": "C25H38O5", "MonoisotopicMass": "430.0",
     "Title": "outside the window"}]}}


def test_pubchem_formula_search_and_properties():
    fetch = pubchem_fetch([
        ("fastformula/C25H38O5", json.dumps({"IdentifierList": {"CID": [1, 2, 3]}})),
        ("property", json.dumps(PROPS)),
    ])
    out = db.PubChemSource().search(Q_SIMVA, fetch, formulas=["C25H38O5"])
    assert [h.name for h in out.hits] == ["synthetic entry A", "synthetic entry B"]
    assert out.hits[0].ids["PubChem CID"] == "1"
    assert out.hits[0].source_version == "live service"
    assert "cid/1,2,3/property" in fetch.calls[1]


def test_pubchem_async_polling_not_found_and_fault():
    waiting = json.dumps({"Waiting": {"ListKey": "42", "Message": "running"}})
    done = json.dumps({"IdentifierList": {"CID": [1]}})
    fetch = pubchem_fetch([("listkey/42", done), ("fastformula", waiting),
                           ("property", json.dumps(PROPS))])
    out = db.PubChemSource().search(Q_SIMVA, fetch, formulas=["C25H38O5"])
    assert len(out.hits) == 2 and any("listkey/42" in c for c in fetch.calls)
    notfound = json.dumps({"Fault": {"Code": "PUGREST.NotFound",
                                     "Message": "none"}})
    assert db.PubChemSource().search(
        Q_SIMVA, pubchem_fetch([("fastformula", notfound)]),
        formulas=["C25H38O5"]).hits == []
    busy = json.dumps({"Fault": {"Code": "PUGREST.ServerBusy",
                                 "Message": "Too many requests"}})
    with pytest.raises(db.SourceError, match="Too many requests"):
        db.PubChemSource().search(Q_SIMVA, pubchem_fetch([("fastformula", busy)]),
                                  formulas=["C25H38O5"])
    stuck = pubchem_fetch([("fastformula", waiting), ("listkey", waiting)])
    with pytest.raises(db.SourceError, match="did not finish"):
        db.PubChemSource(polls=3).search(Q_SIMVA, stuck, formulas=["C25H38O5"])


def test_pubchem_enumerates_formulas_and_limits_them():
    seen = []

    def fetch(url, data=None):
        seen.append(url)
        return db.Response(json.dumps({"Fault": {"Code": "PUGREST.NotFound",
                                                 "Message": "x"}}), "2026-12-10")

    out = db.PubChemSource(max_formulas=3).search(Q_SIMVA, fetch)
    assert len(seen) <= 3 and any("only the 3 best" in n for n in out.notes)
    assert "fastformula/C25H38O5" in seen[0]   # best fit first


# --- fetcher: retries, backoff, cache, throttling
class FakeResp:
    def __init__(self, text):
        self.text = text

    def read(self):
        return self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(code, headers=None):
    import email.message

    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError("http://x", code, "err", msg, None)


def make_opener(sequence):
    calls = []

    def opener(req, timeout=None):
        calls.append((req.full_url, req.data, req.get_header("User-agent")))
        item = sequence[min(len(calls) - 1, len(sequence) - 1)]
        if isinstance(item, Exception):
            raise item
        return FakeResp(item)

    opener.calls = calls
    return opener


def test_fetcher_retries_then_succeeds_and_sets_generic_user_agent():
    sleeps = []
    op = make_opener([http_error(503), http_error(429, {"Retry-After": "3"}), "ok"])
    f = db.HttpFetcher(opener=op, sleep=sleeps.append, min_interval=0)
    assert f("https://example.org/x").text == "ok"
    assert len(op.calls) == 3
    assert op.calls[0][2] == db.USER_AGENT
    assert 3.0 in sleeps and 1.0 in sleeps          # backoff and Retry-After


def test_fetcher_gives_up_and_reports_reason():
    op = make_opener([http_error(500)])
    f = db.HttpFetcher(opener=op, sleep=lambda s: None, retries=2, min_interval=0)
    with pytest.raises(db.SourceError, match="HTTP 500"):
        f("https://example.org/x")
    assert len(op.calls) == 3
    op = make_opener([http_error(404)])
    f = db.HttpFetcher(opener=op, sleep=lambda s: None, min_interval=0)
    with pytest.raises(db.SourceError, match="HTTP 404"):
        f("https://example.org/x")
    assert len(op.calls) == 1                       # not retried
    op = make_opener([urllib.error.URLError("timed out")])
    f = db.HttpFetcher(opener=op, sleep=lambda s: None, retries=1, min_interval=0)
    with pytest.raises(db.SourceError, match="network error"):
        f("https://example.org/x")
    op = make_opener([http_error(503, {"X-Throttling-Control": "On the blacklist."})])
    f = db.HttpFetcher(opener=op, sleep=lambda s: None, min_interval=0)
    with pytest.raises(db.SourceError, match="blocked"):
        f("https://example.org/x")
    assert len(op.calls) == 1


def test_cache_returns_original_retrieval_date_and_avoids_network(tmp_path):
    cache = db.ResponseCache(str(tmp_path / "c.sqlite"))
    op = make_opener(["first"])
    f = db.HttpFetcher(opener=op, cache=cache, min_interval=0)
    a = f("https://example.org/q", "body")
    b = f("https://example.org/q", "body")
    assert a.text == b.text == "first" and len(op.calls) == 1
    assert op.calls[0][1] == b"body"
    assert f("https://example.org/q", "other").text == "first"   # new key
    assert len(op.calls) == 2
    import sqlite3

    with sqlite3.connect(cache.path) as con:   # age the entry
        con.execute("UPDATE cache SET retrieved='2000-01-01'")
    f("https://example.org/q", "body")
    assert len(op.calls) == 3                   # expired -> refetched
    cache.clear()
    f("https://example.org/q", "body")
    assert len(op.calls) == 4


def test_throttle_waits_between_requests():
    sleeps = []
    op = make_opener(["a", "b"])
    f = db.HttpFetcher(opener=op, sleep=sleeps.append, min_interval=5.0)
    f("https://example.org/1")
    f("https://example.org/2")
    assert sleeps and max(sleeps) > 0


# --- local index (HMDB / LMDB style files)
HMDB_XML = """<?xml version="1.0" encoding="UTF-8"?>
<hmdb xmlns="http://www.hmdb.ca">
 <metabolite><accession>HMDB0000122</accession><name>D-Glucose</name>
  <chemical_formula>C6H12O6</chemical_formula>
  <monisotopic_molecular_weight>180.063388</monisotopic_molecular_weight>
  <inchikey>WQZGKKKJIJFFOK-GASJEMHNSA-N</inchikey>
  <secondary_accessions><accession>HMDB00122</accession></secondary_accessions>
 </metabolite>
 <metabolite><accession>HMDB0000001</accession><name>1-Methylhistidine</name>
  <chemical_formula>C7H11N3O2</chemical_formula>
  <monisotopic_molecular_weight>169.085127</monisotopic_molecular_weight>
 </metabolite>
 <metabolite><accession>HMDB9999999</accession><name>no mass, bad formula</name>
  <chemical_formula>not a formula</chemical_formula>
 </metabolite>
</hmdb>
"""


def test_local_import_xml_and_search(tmp_path):
    xml = tmp_path / "hmdb_metabolites.xml"
    xml.write_text(HMDB_XML)
    idx = str(tmp_path / "idx.sqlite")
    info = db.import_local_database(str(xml), idx, "HMDB test file")
    assert info["n_entries"] == 2 and info["n_skipped"] == 1
    src = db.LocalIndexSource(idx)
    q = db.MassQuery(181.0707, "M + H", 5.0)
    out = src.search(q)
    assert [h.name for h in out.hits] == ["D-Glucose"]
    h = out.hits[0]
    assert h.ids["HMDB"] == "HMDB0000122" and h.formula == "C6H12O6"
    assert "HMDB test file" in h.source_version and info["sha256"][:12] in h.source_version
    assert src.search(db.MassQuery(500.0, "M + H", 5.0)).hits == []
    with pytest.raises(db.SourceError):
        db.LocalIndexSource(str(tmp_path / "missing.sqlite")).search(q)


def test_local_import_csv_and_sdf_and_bad_extension(tmp_path):
    csvf = tmp_path / "lmdb.csv"
    csvf.write_text("accession;name;formula;monoisotopic_mass\n"
                    "LM1;Glucose;C6H12O6;180,0634\nLM2;Bad;;\n")
    info = db.import_local_database(str(csvf), str(tmp_path / "a.sqlite"), "csv")
    assert info["n_entries"] == 1 and info["n_skipped"] == 1   # decimal comma ok
    out = db.LocalIndexSource(str(tmp_path / "a.sqlite"), "LMDB").search(
        db.MassQuery(181.0707, "M + H", 5.0))
    assert out.hits[0].ids["LMDB"] == "LM1"
    sdf = tmp_path / "x.sdf"
    sdf.write_text("m\n  x\n\n> <DATABASE_ID>\nHMDB0000122\n\n> <GENERIC_NAME>\n"
                   "D-Glucose\n\n> <FORMULA>\nC6H12O6\n\n> <EXACT_MASS>\n"
                   "180.063388\n\n$$$$\n")
    info = db.import_local_database(str(sdf), str(tmp_path / "b.sqlite"), "sdf")
    assert info["n_entries"] == 1
    out = db.LocalIndexSource(str(tmp_path / "b.sqlite")).search(
        db.MassQuery(181.0707, "M + H", 5.0))
    assert out.hits[0].name == "D-Glucose"
    with pytest.raises(ValueError):
        db.import_local_database(str(tmp_path / "f.pdf"), str(tmp_path / "c"), "x")
