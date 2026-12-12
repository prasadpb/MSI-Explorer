# MSI-Explorer: agent guide

napari plugin for MALDI-MSI (imzML) analysis. v2 goals: (1) rigorous annotation and preprocessing, (2) online database search, (3) spatial pattern / co-localization classification of ion images, (4) LLM chat agent for analysis. See `docs/VALIDATION_PLAN.md` for acceptance criteria (to be written; the user signs off).

**Starting a session: read `docs/HANDOFF.md` first** (state, the test loop, open work).

## Layout
Current (v1): `src/msi_explorer/` — `_widget.py` (main dock widget), `_selection.py` (spectrum/ion-image window), `_maldi_ms_data.py` (`Maldi_MS`: loading, normalization, noise, hotspots, centroiding), `_database.py`, `_metadata.py`, `_reader.py`, `_writer.py`, `_tests/`.

Target (v2), migrate incrementally, don't big-bang:
- `core/` headless computation, no Qt/napari imports
- `db/` online and offline database adapters
- `spatial/` ion-image descriptors, co-localization, clustering
- `llm/` tool-calling agent over `core/`, `db/`, `spatial/`
- `gui/` napari/Qt only; thin wrappers over the above

## Commands
```bash
pip install -e ".[testing]"
QT_QPA_PLATFORM=offscreen pytest src/msi_explorer/_tests
pre-commit run --all-files
```

## Code rules
- Computation must be callable without a GUI (the LLM agent and tests use it).
- Type hints, numpy-style docstrings, pure functions where possible, explicit random seeds.
- No silent data loss: never drop pixels, peaks or spectra without logging counts.
- Keep Python >=3.9 compatible.

## Scientific rules
- Mass tolerances in ppm (state Da only for low-resolution data); always record polarity and adduct.
- Annotations from m/z alone are putative (MSI level 3-4); wording in UI, docs and LLM output must not say "identified" without orthogonal evidence.
- Record normalization type, order of operations and parameters in the result metadata; document how each method treats zeros and noise-removed peaks.
- Co-localization/spatial metrics must state the normalization and pixel mask used.
- Prefer observation / interpretation / hypothesis separation in any generated text.

## Data and network rules
- No raw datasets in git; tests use the bundled example in `_tests/data/` or simulated data. List real benchmark datasets in `docs/datasets.md`.
- Tests never hit the network: use recorded fixtures. Every database hit carries source, version and retrieval date.
- Respect database licenses (e.g. HMDB terms); do not redistribute snapshots without checking.

## LLM agent rules
- The agent may state only values returned by tool calls; no biological claims without computed evidence.
- Every tool call is logged and exportable as a replayable script.
- Privacy mode: send metadata and summary statistics, not raw pixel data, unless the user opts in.

## Git
Develop on the assigned feature branch; do not open PRs unless asked.
