# Handoff for a local Claude Code session

Read this first, then `CLAUDE.md` (rules), `docs/verification_status.md`
(what is verified on which level) and `docs/VALIDATION_PLAN.md`
(acceptance criteria; sign-offs are the user's). A new session has no memory of
earlier chats: this file and the local files below are the memory.

## Where things stand

Branch `claude/determined-shannon-2a8m52` (no PR open). Implemented and
tested offline: metadata, targeted ion images, segmentation, spatial patterns
and co-localisation, optical registration, online database search, LLM chat
agent, multi-dataset compare window, mass-error window, isobar flags,
benchmark / audit / anatomy / label-enrichment tools, numba performance
engine.

**Results on the user's real data are deliberately not in this public
repository.** They are in:

* `HANDOFF_PRIVATE.md` in the repository folder, if the user has copied it
  there (git-ignored), and
* the newest files in the local report folders (`reports_local/`,
  `benchmark_reports/`, `audit_reports/`, `anatomy_reports/`,
  `enrichment_reports/`). `reports_local/<stamp>/suite_summary.md` compares each
  run with the previous one.

Read those before changing anything, and do not copy compound names, m/z lists
or numbers from them into committed files.

## The loop (do this, in small steps)

1. `git pull`; copy `local_config.example.json` to `local_config.json` and fill
   in the paths (git-ignored; ask the user for paths if missing).
2. `python tools/run_suite.py --config local_config.json` (about 10 min; use
   `--only benchmark,enrichment` for quick checks). Read
   `reports_local/<stamp>/suite_summary.md` and the `.log` of any step with a
   non-zero exit.
3. Investigate what is flagged (CHANGED, SLOWER, FAIL, exit != 0). Fix in small
   steps, each with a test (headless: set `QT_API=pyqt5` and
   `QT_QPA_PLATFORM=offscreen`; `python -m pytest src/msi_spa/_tests` runs
   clean as one command as of 2026-12-13 — a prior crash in the whole-suite run
   was `test_metadata.py` constructing a `QWidget` with no `QApplication`, fixed
   by adding the same `app` fixture the other GUI tests use. If a future whole-
   suite run aborts again, bisect with explicit files before assuming the same
   cause).
4. Re-run the affected tool, then commit and push to this branch only.
5. Report to the user: observation / interpretation / hypothesis, numbers from
   the reports, what changed in the code, what you could not verify.

## Open work (highest value first)

1. Run the label enrichment on the real labelled / unlabelled pair; check the
   per-isotopologue table for control ratios far from theory (the control was
   acquired later with a different wash).
2. Anatomy scoring after the user paints regions on the template; retune the
   spatial class thresholds on real tissue only with evidence (they are tuned on
   simulated data).
3. Investigate strong peaks that sit 6-9 ppm from their database entry with no
   database neighbour, and the local mass-error dip reported by the benchmark.
4. Report parent / `_M0` duplicate entries once; count entries that share one
   peak (within 1 ppm) as one detection in all summaries.
5. Verify on real data: mass-error window, isobar column, multi-dataset, chat
   agent (needs a key or local Ollama), installer on a second PC.
6. ~~Peak memory (about 2.5x the file size).~~ ~~`mean_spectrum`
   performance.~~ Done 2026-12-13 and 2026-12-17; see `docs/performance.md`'s
   two dated sections: the real-data memory measurement (closer to ~1.75x
   the file size and falling with file size, not a fixed ~2.5x), the
   Windows fix to `tools/benchmark_performance.py`, and two `mean_spectrum`
   fixes (pass-1 key-range vectorisation, then the pass-2 merge/bin fix
   that turned out to be the real cost) with before/after numbers and the
   trade-offs considered for each. Real-dataset `mean_spectrum`: ~34-40 s
   before either fix, ~3.8 s after both (~9-10x).

## Hard rules for this machine

* Never write to the data folders. Raw data, the database spreadsheet, the HE
  image, reports and `local_config.json` are git-ignored: never `git add -f` them.
* No shell redirection (`<` or `>`) and no angle-bracket placeholders in
  commands; pass paths as plain arguments. An earlier accident truncated an
  imzML that way (restored from a previous version).
* The repository is public: commit code, tests and docs only; no dataset
  names, compound lists, m/z lists, paths, images or report contents.
* Annotations from m/z alone are putative (MSI level 3-4); never write
  "identified" or "confirmed". Mass tolerances in ppm. Record normalisation,
  mask, seed.
* Do not change thresholds or class definitions without a measured reason.
* Stop and ask the user for: region painting, missing paths, anything
  destructive, scientific decisions the data cannot settle.
