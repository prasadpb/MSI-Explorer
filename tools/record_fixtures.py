"""Record live responses of the online sources as test fixtures.

Run by hand (needs internet); the tests never touch the network:

    python tools/record_fixtures.py [--sources chebi lipidmaps pubchem]

Only masses/formulas are sent. Output: src/msi_explorer/_tests/data/online/
recorded.json, keyed by request, each with its response text and date.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("QT_API", "pyqt6")

from msi_explorer import _online_db as db  # noqa: E402

QUERIES = {
    "chebi": [("M + H", 419.2792, 5.0), ("M - H", 179.0561, 5.0)],
    "lipidmaps": [("M - H", 255.2330, 5.0), ("M + H", 279.2319, 5.0)],
    "pubchem": [("M + H", 419.2792, 5.0), ("M - H", 179.0561, 5.0)],
}
SOURCES = {"chebi": db.ChebiSource(), "lipidmaps": db.LipidMapsSource(),
           "pubchem": db.PubChemSource()}
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "msi_explorer",
                   "_tests", "data", "online", "recorded.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    args = ap.parse_args()
    real = db.HttpFetcher()
    store = {}
    if os.path.exists(OUT):
        store = json.load(open(OUT, encoding="utf-8"))

    def fetch(url, data=None):
        resp = real(url, data)
        store[f"{url}\n{data or ''}"] = {"text": resp.text,
                                         "retrieved": resp.retrieved}
        return resp

    for name in args.sources:
        for adduct, mz, tol in QUERIES[name]:
            try:
                out = SOURCES[name].search(db.MassQuery(mz, adduct, tol), fetch)
                print(f"{name} {adduct} {mz}: {len(out.hits)} hits "
                      f"(total {out.total})")
            except db.SourceError as err:
                print(f"{name} {adduct} {mz}: FAILED {err}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=1, sort_keys=True)
    print("saved", len(store), "responses to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
