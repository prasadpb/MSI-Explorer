# Benchmark datasets

Raw datasets are never committed. Record here which real data were used, where
they come from and what was checked.

## Deuterated mouse kidney (MALDI-FTICR/Orbitrap, negative mode)

| item | value |
|---|---|
| METASPACE dataset | `2024-09-28_16h12m14s` (public), https://metaspace2020.org/dataset/2024-09-28_16h12m14s |
| name | `231127_SK_labeledkidney_hexane_washed_NEDC_MALDI_40um` |
| acquisition | negative polarity, Q-Exactive HF, resolving power 120 000 at m/z 200, 40 um pixels, NEDC matrix |
| local copy used | 44 048 spectra, 193 x 272 px, profile mode, 2.6 GB `.ibd` |
| curated database | `Kidney-MetaDabase` (186 entries incl. D-labelled isotopologues M0..M7), supplied by the data owner; not redistributed here |
| citation | add the publication of the curated benchmark (data owner) |

How to run (data stay on your computer):

```bash
python tools/audit_dataset.py <file>.imzML --out audit_reports
python tools/benchmark_database.py <file>.imzML <Kidney-MetaDabase.xlsx> --out benchmark_reports
```

`benchmark_database.py` reports, per database entry, the apex mass error (ppm),
local SNR, background-corrected ion image, on/off-tissue ratio and spatial
class, and for `_M<n>` families the raw mass isotopologue distribution and the
D versus 13C separation. See the header of the script for definitions.
Agreement of an m/z with a database entry is putative (MSI level 3-4).

Independent cross-check (public annotations, METASPACE, FDR <= 20 %, 868
annotations): 29 of the 186 curated m/z values coincide with an annotation
within 3 ppm (6 at FDR <= 10 %). METASPACE annotates sum formulas from HMDB and
CoreMetabolome, so low overlap says the sets differ in scope, not that either
is wrong.
