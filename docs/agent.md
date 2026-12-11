# Chat agent (analysis assistant)

An optional assistant that runs the plug-in's analyses from plain-language requests and reports what they return. It is a convenience layer: every number comes from a tool call that you can see, and every call is logged and replayable without any language model.

## Set-up

Choose a **Provider** in the window:

* **Anthropic API** (below), or
* **Local / OpenAI-compatible server (Ollama)** - no key, nothing leaves your computer. See "Local model (Ollama)" below.

### Anthropic API

1. `pip install "msi-explorer[llm]"` (installs the `anthropic` package; or `pip install anthropic`). Install it inside the `msi-explorer` conda environment.
2. Provide an API key from your own Anthropic account: set the `ANTHROPIC_API_KEY` environment variable before starting, or type the key into the chat window (kept in memory only, never written to disk, logs or exports).
3. Load a dataset, then click **Chat agent**.

The model name is editable in the window (default `claude-sonnet-5-5`); change it if that model is retired.

### Local model (Ollama)

1. Install Ollama (ollama.com) and pull a model that supports tool calling, e.g. `ollama pull qwen2.5:14b` (also Llama 3.1+, Mistral). Larger models choose parameters and read results more reliably; small ones over-interpret more, so read the tool lines.
2. The agent's instructions plus tool definitions take about 3,000 tokens. Ollama's default context may be too small and silently truncate them: start it with a larger context, e.g. set the environment variable `OLLAMA_CONTEXT_LENGTH=16384` before starting Ollama.
3. In the chat window choose *Local / OpenAI-compatible server*, keep `http://localhost:11434/v1`, enter the model name (as in `ollama list`), leave the key empty, and click **Test connection**: it lists the models the server offers (no data is sent). "cannot reach the model server" / WinError 10061 means Ollama is not running. Hover over any field for a tooltip.

The same option works for LM Studio, vLLM or an institutional gateway (enter its `/v1` address and, if needed, a key). The banner states whether the server is on this computer; for any other address it warns that summaries leave your machine. Tool calling quality of local models is untested by the developers: check every number against the tool lines, as with any provider.

## What it can do

Read-only analysis through these tools: dataset summary and processing state; the most intense peaks of the mean spectrum (`top_peaks`, ranked by mean intensity - not tissue-specific, often matrix or background); summary statistics of an ion image; targeted extraction of up to 200 ions; segmentation (PCA+k-means, spatially-aware Ward, NMF) and a k scan; spatial-pattern classification and co-localization of extracted ions; annotation of an m/z against ChEBI, LIPID MAPS, PubChem and your local HMDB/LMDB index; listing and describing stored results.

Examples: "summarize the dataset"; "extract 328.9 and 385.1 with 5 ppm and describe their spatial patterns"; "segment into 4 clusters with seed 0 and list the marker m/z"; "which ions co-localize with 385.1?".

## What it cannot do

It cannot change the data or pre-processing (use the Pre-processing panel), read or write files, open layers in napari, or reach the network - except `annotate_mz`, and only if you tick **Allow online database queries**. Results of annotation are putative (MSI level 3-4).

## Privacy

* Default: **summaries only**. The model receives metadata (file names are removed), counts, m/z values, ppm errors, descriptors and marker tables. It never receives spectra, ion-image pixels or label maps; every tool result passes a filter that replaces arrays by their shape and a few statistics and caps the size.
* Optional **image excerpts**: when enabled, the model may request a block-averaged crop (at most 32 x 32, scaled 0-1) of a stored ion image. You see what would be sent and approve each one.
* Even summaries describe your project (m/z values, tissue structure). Check your organisation's policy before using an external model.
* The conversation is sent to the provider you configured; this plug-in stores none of it except what you export.

## Reading the answers

* Tool calls and result summaries appear in the transcript; the answer should separate **Observation** (tool output), **Interpretation** and **Hypothesis / next step**.
* A warning "Numbers in this answer that no tool returned" means the assistant wrote a number that does not appear in any tool result or in your message (rounding allowed). Treat that number as unverified. The check does not catch correct numbers that are interpreted wrongly, and derived numbers (differences, ratios) may be flagged.
* Pattern classes use thresholds tuned on simulated data; segmentation and the k scan are descriptive heuristics.

## Reproducibility

**Export session script** writes a Python file that repeats the logged calls (resolved arguments, explicit seeds) on your imzML file without any language model and tells you whether each result is identical (SHA-256 of the result). Apply the same pre-processing first; the script header records it. Online annotation calls are skipped unless you enable them and are not expected to be byte-identical (databases change).
**Export transcript + log** writes the conversation and the tool log (JSON).

## Manual smoke test with your key

`python tools/agent_smoke.py path/to/file.imzML` runs a short scripted conversation against the real API (uses your key, costs a few cents) and prints each tool call and the answer.


## Added tools (toolset 3)
- `mass_error`: per-pixel mass error statistics of one ion (median, robust SD, 5-95 %, trend vs intensity and position; no pixel data).
- `interferences`: which m/z values have duplicates or isobaric neighbours at a stated resolving power.
