"""Database sources for m/z annotation (headless).

Network access happens only through a ``fetch`` callable
``fetch(url, data=None) -> Response`` so that every adapter can be tested on
recorded responses. ``HttpFetcher`` is the real implementation (stdlib only):
bounded retries with backoff, a minimum interval between requests, a generic
User-Agent, and an optional on-disk cache that remembers the original
retrieval date. Only masses, formulas and adducts are ever sent.

Every hit carries source, source version and retrieval date.
"""
import datetime
import hashlib
import html
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

from ._adducts import neutral_composition, parse_adduct
from ._formulas import (
    enumerate_formulas,
    format_formula,
    monoisotopic_mass,
    parse_formula,
)

USER_AGENT = "msi-explorer-annotation"
CHEBI_URL = "https://www.ebi.ac.uk/chebi/backend/api/public/advanced_search/"
LIPIDMAPS_URL = "https://www.lipidmaps.org/rest/moverz/LMSD/"
PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"


class SourceError(Exception):
    """A source could not be queried (network, service or format error)."""


@dataclass
class Response:
    text: str
    retrieved: str  # ISO date of the original retrieval


@dataclass
class MassQuery:
    """What is searched: one observed m/z with its adduct and tolerance."""

    mz: float
    adduct: str
    tol_ppm: float
    limits: dict = field(default_factory=dict)  # element limits for formulas

    @property
    def neutral_mass(self):
        from ._adducts import neutral_from_mz

        return neutral_from_mz(self.mz, self.adduct)

    @property
    def window_da(self):
        return self.neutral_mass * self.tol_ppm * 1e-6


@dataclass
class Hit:
    """One database entry that matched the query."""

    name: str
    formula: str            # neutral formula, Hill order ('' if unknown)
    neutral_mass: float     # monoisotopic, from the source or the formula
    ids: dict               # e.g. {"ChEBI": "CHEBI:9150"}
    source: str
    source_version: str
    retrieved: str
    detail: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class SearchOutcome:
    hits: list
    total: int = 0          # entries the source reports for the query
    notes: list = field(default_factory=list)

    @property
    def truncated(self):
        return max(self.total - len(self.hits), 0)


# ----------------------------------------------------------------------
# fetching
class ResponseCache:
    """SQLite cache of responses keyed by request, storing the retrieval date."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY,"
                       " url TEXT, retrieved TEXT, text TEXT)")

    def _db(self):
        return sqlite3.connect(self.path)

    @staticmethod
    def key(url, data):
        return hashlib.sha256(f"{url}\n{data or ''}".encode()).hexdigest()

    def get(self, url, data=None, max_age_days=30):
        with self._db() as db:
            row = db.execute("SELECT retrieved, text FROM cache WHERE key=?",
                             (self.key(url, data),)).fetchone()
        if not row:
            return None
        age = (datetime.date.today()
               - datetime.date.fromisoformat(row[0])).days
        if max_age_days is not None and age > max_age_days:
            return None
        return Response(row[1], row[0])

    def put(self, url, data, response):
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                       (self.key(url, data), url, response.retrieved,
                        response.text))

    def clear(self):
        with self._db() as db:
            db.execute("DELETE FROM cache")


def default_cache_path():
    return os.path.join(os.path.expanduser("~"), ".msi_explorer",
                        "online_cache.sqlite")


class HttpFetcher:
    """
    Real network access (stdlib). Retries 429/5xx/timeouts with backoff.

    Parameters
    ----------
    timeout : float
        seconds per request
    retries : int
        additional attempts after the first
    min_interval : float
        minimum seconds between two requests to the same host
    cache : ResponseCache, optional
    opener, sleep : injectable for tests
    """

    def __init__(self, timeout=30.0, retries=3, min_interval=0.3, cache=None,
                 opener=None, sleep=time.sleep, max_age_days=30):
        self.timeout, self.retries = timeout, retries
        self.min_interval, self.cache = min_interval, cache
        self.opener = opener or urllib.request.urlopen
        self.sleep = sleep
        self.max_age_days = max_age_days
        self._last = {}

    def __call__(self, url, data=None):
        if self.cache is not None:
            hit = self.cache.get(url, data, self.max_age_days)
            if hit is not None:
                return hit
        host = urllib.parse.urlparse(url).netloc
        body = data.encode() if isinstance(data, str) else data
        last_error = "unknown error"
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic()
                                        - self._last.get(host, -1e9))
            if wait > 0:
                self.sleep(wait)
            self._last[host] = time.monotonic()
            req = urllib.request.Request(
                url, data=body, headers={
                    "User-Agent": USER_AGENT,
                    **({"Content-Type": "application/json"} if body else {}),
                })
            try:
                with self.opener(req, timeout=self.timeout) as resp:
                    text = resp.read().decode("utf-8", errors="replace")
                out = Response(text, datetime.date.today().isoformat())
                if self.cache is not None:
                    self.cache.put(url, data, out)
                return out
            except urllib.error.HTTPError as err:
                last_error = f"HTTP {err.code}"
                extra = ""
                try:
                    note = err.headers.get("X-Throttling-Control", "")
                    if "blacklist" in note.lower():
                        extra = " (this network address is blocked by the service)"
                        last_error += extra
                        break
                except Exception:
                    pass
                if err.code not in (429, 500, 502, 503, 504):
                    break
                retry_after = err.headers.get("Retry-After") if err.headers \
                    else None
                delay = min(float(retry_after), 30.0) if retry_after and \
                    retry_after.replace(".", "").isdigit() else 2.0 ** attempt
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                last_error = f"network error: {getattr(err, 'reason', err)}"
                delay = 2.0 ** attempt
            if attempt < self.retries:
                self.sleep(delay)
        raise SourceError(f"{host}: {last_error}")


# ----------------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>")


def clean_name(text):
    """Strip HTML tags/entities that some services put into names."""
    return html.unescape(_TAG.sub("", text or "")).strip()


def _hill(formula):
    try:
        return format_formula(parse_formula(formula))
    except ValueError:
        return ""


# ----------------------------------------------------------------------
class ChebiSource:
    """ChEBI 2.0 advanced search by monoisotopic mass range (CC BY 4.0)."""

    name = "ChEBI"

    def __init__(self, three_star_only=True, page_size=50, max_hits=100):
        self.three_star_only = three_star_only
        self.page_size, self.max_hits = page_size, max_hits

    def search(self, query, fetch):
        lo = query.neutral_mass - query.window_da
        hi = query.neutral_mass + query.window_da
        body = json.dumps({"monoisotopicmass_specification": {
            "and_specification": [{"init_range": round(lo, 6),
                                   "final_range": round(hi, 6)}]}})
        hits, total, version, retrieved = [], 0, "not reported", ""
        page = 1
        while True:
            url = (f"{CHEBI_URL}?three_star_only="
                   f"{str(self.three_star_only).lower()}"
                   f"&size={self.page_size}&page={page}")
            resp = fetch(url, body)
            page_hits, total, idx = parse_chebi(resp.text, resp.retrieved)
            version = idx or version
            retrieved = resp.retrieved
            hits += page_hits
            if len(hits) >= min(total, self.max_hits) or not page_hits:
                break
            page += 1
        for h in hits:
            h.source_version = version
        notes = []
        if total > len(hits):
            notes.append(f"ChEBI: {total - len(hits)} further entries in the "
                         "mass window not retrieved")
        return SearchOutcome(hits[:self.max_hits], total, notes)


def parse_chebi(text, retrieved):
    """Parse an advanced_search response -> (hits, total, index name)."""
    try:
        data = json.loads(text)
        results = data["results"]
        total = int(data.get("total", len(results)))
    except (ValueError, KeyError, TypeError) as err:
        raise SourceError(f"ChEBI: unexpected response ({err})")
    hits, index = [], ""
    for r in results:
        src = r.get("_source", {})
        index = r.get("_index", index)
        try:
            mass = float(src["monoisotopicmass"])
        except (KeyError, TypeError, ValueError):
            continue
        ids = {"ChEBI": src.get("chebi_accession", "")}
        if src.get("inchikey"):
            ids["InChIKey"] = src["inchikey"]
        hits.append(Hit(
            name=clean_name(src.get("ascii_name") or src.get("name", "")),
            formula=_hill(src.get("formula", "")), neutral_mass=mass,
            ids=ids, source="ChEBI", source_version="", retrieved=retrieved,
            detail={"stars": src.get("stars"), "charge": src.get("charge")},
        ))
    return hits, total, index


# ----------------------------------------------------------------------
LIPIDMAPS_IONS = {
    "M + H": "M+H", "M + Na": "M+Na", "M + K": "M+K", "M + NH4": "M+NH4",
    "M - H": "M-H", "M + 2H": "M+2H",
}


class LipidMapsSource:
    """LIPID MAPS structure database (LMSD) m/z search (free, attribution)."""

    name = "LIPID MAPS"

    def search(self, query, fetch):
        ion = LIPIDMAPS_IONS.get(query.adduct)
        if ion is None:
            return SearchOutcome([], 0, [
                f"LIPID MAPS: adduct '{query.adduct}' is not supported by its "
                "m/z search (supported: " + ", ".join(LIPIDMAPS_IONS) + ")"])
        tol_da = query.mz * query.tol_ppm * 1e-6
        url = (f"{LIPIDMAPS_URL}{query.mz:.5f}/"
               f"{urllib.parse.quote(ion, safe='-')}/{tol_da:.5f}")
        resp = fetch(url)
        hits = parse_lipidmaps(resp.text, resp.retrieved, query.adduct)
        return SearchOutcome(hits, len(hits))


def parse_lipidmaps(text, retrieved, adduct):
    """Parse the tab-separated table of the moverz service."""
    body = re.sub(r"</?pre>", "", text).strip("\n")
    if not body.strip():
        return []
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("Input m/z"):
        raise SourceError("LIPID MAPS: unexpected response format")
    hits = []
    for ln in lines[1:]:
        f = [c.strip() for c in ln.split("\t")]
        if len(f) < 6:
            continue
        ion_formula = f[4]
        try:
            neutral = neutral_composition(parse_formula(ion_formula), adduct)
        except ValueError:
            neutral = None
        if not neutral:
            continue
        lm_id = next((c for c in f[6:] if re.match(r"^LM[A-Z]{2}\d+", c)), "")
        sub = next((c for c in f[6:] if "[" in c), "")
        hits.append(Hit(
            name=f[3], formula=format_formula(neutral),
            neutral_mass=monoisotopic_mass(neutral),
            ids={"LIPID MAPS": lm_id} if lm_id else {},
            source="LIPID MAPS", source_version="LMSD (live service)",
            retrieved=retrieved,
            detail={"category": f[6] if len(f) > 6 else "", "class": sub},
        ))
    return hits


# ----------------------------------------------------------------------
class PubChemSource:
    """
    PubChem PUG REST (public domain). PubChem has no mass-range search in
    PUG REST, so candidate formulas for the neutral mass are enumerated
    (``_formulas.enumerate_formulas``) and looked up with ``fastformula``;
    names and masses come from the property service.
    """

    name = "PubChem"

    def __init__(self, max_formulas=10, per_formula=20, polls=5):
        self.max_formulas, self.per_formula, self.polls = \
            max_formulas, per_formula, polls

    def search(self, query, fetch, formulas=None):
        if formulas is None:
            formulas = [f for f, _, _ in enumerate_formulas(
                query.neutral_mass, query.tol_ppm, query.limits or None)]
        notes, hits = [], []
        if len(formulas) > self.max_formulas:
            notes.append(f"PubChem: only the {self.max_formulas} best-fitting "
                         f"of {len(formulas)} candidate formulas were looked up")
        for formula in formulas[: self.max_formulas]:
            cids = self._cids(formula, fetch)
            if not cids:
                continue
            ids = ",".join(str(c) for c in cids[: self.per_formula])
            url = (f"{PUBCHEM_URL}compound/cid/{ids}/property/"
                   "Title,MolecularFormula,MonoisotopicMass,InChIKey/JSON")
            resp = fetch(url)
            hits += parse_pubchem_properties(resp.text, resp.retrieved)
            if len(cids) > self.per_formula:
                notes.append(f"PubChem: {formula} has more than "
                             f"{self.per_formula} entries; first shown")
        lo = query.neutral_mass - query.window_da
        hi = query.neutral_mass + query.window_da
        hits = [h for h in hits if lo <= h.neutral_mass <= hi]
        return SearchOutcome(hits, len(hits), notes)

    def _cids(self, formula, fetch):
        url = (f"{PUBCHEM_URL}compound/fastformula/{formula}/cids/JSON"
               f"?MaxRecords={self.per_formula + 1}&AllowOtherElements=false")
        for _ in range(self.polls):
            resp = fetch(url)
            try:
                data = json.loads(resp.text)
            except ValueError:
                raise SourceError("PubChem: response is not JSON")
            if "IdentifierList" in data:
                return data["IdentifierList"].get("CID", [])
            if "Waiting" in data:  # asynchronous search: poll the list key
                key = data["Waiting"].get("ListKey")
                url = f"{PUBCHEM_URL}compound/listkey/{key}/cids/JSON"
                continue
            if "Fault" in data:
                if data["Fault"].get("Code") == "PUGREST.NotFound":
                    return []
                raise SourceError("PubChem: " + data["Fault"].get(
                    "Message", "service error"))
            return []
        raise SourceError("PubChem: search did not finish in time")


def parse_pubchem_properties(text, retrieved):
    try:
        props = json.loads(text)["PropertyTable"]["Properties"]
    except (ValueError, KeyError, TypeError) as err:
        raise SourceError(f"PubChem: unexpected response ({err})")
    hits = []
    for p in props:
        try:
            mass = float(p["MonoisotopicMass"])
        except (KeyError, TypeError, ValueError):
            continue
        ids = {"PubChem CID": str(p.get("CID", ""))}
        if p.get("InChIKey"):
            ids["InChIKey"] = p["InChIKey"]
        hits.append(Hit(
            name=p.get("Title", ""), formula=_hill(p.get("MolecularFormula", "")),
            neutral_mass=mass, ids=ids, source="PubChem",
            source_version="live service", retrieved=retrieved))
    return hits


# ----------------------------------------------------------------------
# local index (HMDB / LMDB downloaded by the user; never redistributed)
def default_index_path():
    return os.path.join(os.path.expanduser("~"), ".msi_explorer",
                        "local_index.sqlite")


def _strip(tag):
    return tag.rsplit("}", 1)[-1]


def _iter_xml_entries(path):
    """Stream entries (children of the root element) from an HMDB-style XML
    (also used by LMDB): yields dicts of their direct text fields."""
    depth = 0
    entry = {}
    for event, elem in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            depth += 1
            continue
        if depth == 3 and elem.text and elem.text.strip():
            entry.setdefault(_strip(elem.tag), elem.text.strip())
        if depth == 2:
            yield entry
            entry = {}
            elem.clear()
        depth -= 1


def _entry_from_xml(e):
    mass = e.get("monisotopic_molecular_weight") or \
        e.get("monoisotopic_molecular_weight")
    return (e.get("accession", ""), e.get("name", ""),
            e.get("chemical_formula", ""), mass, e.get("inchikey", ""))


def _iter_csv_entries(path):
    import csv

    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        for row in csv.DictReader(f, delimiter=delim):
            low = {k.strip().lower(): (v or "").strip()
                   for k, v in row.items() if k}

            def pick(*names):
                return next((low[n] for n in names if low.get(n)), "")

            yield (pick("accession", "id", "database_id", "hmdb_id"),
                   pick("name", "generic_name", "common_name"),
                   pick("formula", "chemical_formula"),
                   pick("monoisotopic_mass", "monisotopic_molecular_weight",
                        "exact_mass", "monoisotopic_molecular_weight",
                        "mono_mass"),
                   pick("inchikey", "inchi_key"))


def _iter_sdf_entries(path):
    keymap = {"DATABASE_ID": "acc", "HMDB_ID": "acc", "GENERIC_NAME": "name",
              "NAME": "name", "FORMULA": "formula", "EXACT_MASS": "mass",
              "MONOISOTOPIC_MASS": "mass", "INCHI_KEY": "ikey",
              "INCHIKEY": "ikey"}
    cur, field_name = {}, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("$$$$"):
                yield (cur.get("acc", ""), cur.get("name", ""),
                       cur.get("formula", ""), cur.get("mass", ""),
                       cur.get("ikey", ""))
                cur, field_name = {}, None
            elif line.startswith("> <"):
                field_name = keymap.get(line[3:line.index(">", 3)])
            elif field_name and line.strip():
                cur.setdefault(field_name, line.strip())
                field_name = None


def import_local_database(path, db_path, label, sha256_of=None):
    """
    Import an HMDB/LMDB-style XML, CSV or SDF file into the local index.

    Returns
    -------
    dict(label, n_entries, n_skipped, sha256, imported)
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xml":
        rows = (_entry_from_xml(e) for e in _iter_xml_entries(path))
    elif ext in (".csv", ".tsv", ".txt"):
        rows = _iter_csv_entries(path)
    elif ext == ".sdf":
        rows = _iter_sdf_entries(path)
    else:
        raise ValueError("Supported files: .xml (HMDB/LMDB), .csv, .sdf")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    n = skipped = 0
    with sqlite3.connect(db_path) as db:
        db.execute("DROP TABLE IF EXISTS entries")
        db.execute("DROP TABLE IF EXISTS meta")
        db.execute("CREATE TABLE entries (acc TEXT, name TEXT, formula TEXT,"
                   " mass REAL, inchikey TEXT)")
        db.execute("CREATE TABLE meta (label TEXT, sha256 TEXT, imported TEXT,"
                   " file TEXT, n INTEGER)")
        batch = []
        for acc, name, formula, mass, ikey in rows:
            try:
                m = float(mass.replace(",", ".")) if mass else \
                    monoisotopic_mass(formula)
            except (ValueError, TypeError):
                skipped += 1
                continue
            batch.append((acc, name, _hill(formula), m, ikey))
            n += 1
            if len(batch) >= 5000:
                db.executemany("INSERT INTO entries VALUES (?,?,?,?,?)", batch)
                batch = []
        db.executemany("INSERT INTO entries VALUES (?,?,?,?,?)", batch)
        db.execute("CREATE INDEX idx_mass ON entries(mass)")
        imported = datetime.date.today().isoformat()
        db.execute("INSERT INTO meta VALUES (?,?,?,?,?)",
                   (label, h.hexdigest(), imported, os.path.basename(path), n))
    return {"label": label, "n_entries": n, "n_skipped": skipped,
            "sha256": h.hexdigest(), "imported": imported}


class LocalIndexSource:
    """Mass search in the local index built by ``import_local_database``."""

    def __init__(self, db_path=None, name="HMDB"):
        self.db_path = db_path or default_index_path()
        self.name = name

    def available(self):
        return os.path.exists(self.db_path)

    def search(self, query, fetch=None):
        if not self.available():
            raise SourceError(f"{self.name}: no local file imported yet")
        lo = query.neutral_mass - query.window_da
        hi = query.neutral_mass + query.window_da
        with sqlite3.connect(self.db_path) as db:
            label, sha, imported, n = db.execute(
                "SELECT label, sha256, imported, n FROM meta").fetchone()
            rows = db.execute(
                "SELECT acc, name, formula, mass, inchikey FROM entries "
                "WHERE mass BETWEEN ? AND ? ORDER BY mass", (lo, hi)).fetchall()
        version = f"{label} (sha256 {sha[:12]}, imported {imported})"
        hits = [Hit(name=name, formula=formula, neutral_mass=mass,
                    ids={self.name: acc, **({"InChIKey": ik} if ik else {})},
                    source=self.name, source_version=version,
                    retrieved=imported)
                for acc, name, formula, mass, ik in rows]
        return SearchOutcome(hits, len(hits))
