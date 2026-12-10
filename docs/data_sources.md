# Data sources used by the annotation tools

The online search sends **only masses, formulas and adducts** (never file
names, paths or spectra) with the generic user agent `msi-explorer-annotation`.
Every hit stores source, source version and retrieval date; responses are
cached locally (`~/.msi_explorer/online_cache.sqlite`, entries older than 30
days are refetched; "Clear cache" in the window removes them).

| Source | Access | Terms / citation | Notes |
|---|---|---|---|
| PubChem (NCBI) | PUG REST, `fastformula` + property service | Public domain; follow the NCBI usage policy (here at most about 3 requests/s). Cite Kim et al., *Nucleic Acids Res.* | No mass-range search in PUG REST: candidate formulas are enumerated from the mass (CHNOPS + optional halogens, DBE rules), then looked up. No release version: "live service" + retrieval date. |
| ChEBI 2.0 (EMBL-EBI) | REST `advanced_search`, monoisotopic mass range | CC BY 4.0; cite Hastings et al., *Nucleic Acids Res.* | Version = index name returned by the service. Three-star (curated) entries by default. |
| LIPID MAPS (LMSD) | REST `moverz` m/z search | Free for research with attribution; check the LIPID MAPS terms for commercial use. Cite Sud et al., *Nucleic Acids Res.* | Ions supported by the service: M+H, M+Na, M+K, M+NH4, M-H, M+2H. The service returns no LM_ID in this table. |
| HMDB / LMDB (local) | **You** download the XML/CSV/SDF under the database's terms and import it | Terms restrict redistribution: nothing is bundled or committed; the index stays in `~/.msi_explorer/local_index.sqlite`. Cite the database. | Version = your label + file SHA-256 + import date. |

KEGG is deliberately not used (academic-only REST terms, no bulk use).

## Test fixtures

`src/msi_explorer/_tests/data/online/recorded.json` holds small responses
recorded live on 2026-12-10 with `tools/record_fixtures.py` (ChEBI and
LIPID MAPS, a few hundred rows in total, used here only for software tests;
attribution as above). The PubChem tests use **synthetic responses written
from the PUG REST documentation format**, because PubChem refused the
recording environment; re-run `python tools/record_fixtures.py --sources
pubchem` on a machine with normal internet access to replace them with real
recordings.

## Adduct arithmetic

Ion masses are those of the original plug-in (`_adducts.py`): proton mass for
`+H`, ion masses for Na/K/NH4, neutral atomic mass for Cl/Br (the electron
mass, 0.55 mDa, is not added, about 1 ppm at m/z 500). Tolerances in this
module are always ppm; `ppm = (observed - theoretical) / theoretical * 1e6`.

## Chat agent and the language-model provider

The optional chat agent (docs/agent.md) sends the conversation, tool descriptions and tool-result *summaries* (counts, m/z, ppm, descriptors; no spectra or pixel data; file names removed) to the Anthropic API with the key you provide. When you allow online queries it can trigger the database searches above on your behalf; those requests still carry only masses, formulas and adducts. Review your organisation's data policy before use.
