"""Append-only tool-call log and replayable script export.

The log holds, per call: sequence number, UTC time, tool, *resolved*
arguments (defaults filled, seeds explicit), the SHA-256 of the sanitized
result, whether the call is replayable offline, and the software and tool-set
versions. It never holds the API key, prompts, file paths or results.
"""
import json
import pprint
import time

from . import TOOLSET_VERSION
from .tools import Outcome


def _software_version():
    try:
        from importlib.metadata import version

        return version("MSI-Explorer")
    except Exception:
        return "unknown"


class ToolLog:
    def __init__(self, model_name=""):
        self.model_name = model_name
        self.entries = []
        self.software = _software_version()

    def append(self, outcome: Outcome):
        entry = {
            "seq": len(self.entries) + 1,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool": outcome.tool,
            "args": outcome.args,
            "error": outcome.error,
            "replayable": outcome.replayable,
            "result_sha256": outcome.digest,
            "software": self.software,
            "toolset": TOOLSET_VERSION,
            "model": self.model_name,
        }
        self.entries.append(entry)
        return entry

    def to_jsonl(self):
        return "\n".join(json.dumps(e, sort_keys=True) for e in self.entries)

    @classmethod
    def from_jsonl(cls, text):
        log = cls()
        log.entries = [json.loads(line) for line in text.splitlines()
                       if line.strip()]
        return log


SCRIPT_HEADER = '''\
"""Replay of an MSI-Explorer agent session (no language model involved).

Generated {when}; software {software}, tool set {toolset}.
Set IMZML_PATH to the same imzML file, apply the same pre-processing in the
GUI (the log of the original session recorded: {processing}), then run.
Calls to online databases are skipped unless ALLOW_ONLINE = True; their
results depend on the databases at retrieval time and are not byte-comparable.
"""
import sys

from msi_explorer._maldi_ms_data import Maldi_MS
from msi_explorer.llm.session import AnalysisSession
from msi_explorer.llm.tools import run_tool

IMZML_PATH = "path/to/your_file.imzML"
ALLOW_ONLINE = False

CALLS = {calls}


def main():
    ms = Maldi_MS(IMZML_PATH)
    session = AnalysisSession(ms, allow_online=ALLOW_ONLINE)
    mismatches = 0
    for call in CALLS:
        if not call["replayable"] and not ALLOW_ONLINE:
            print(f"#{{call['seq']}} {{call['tool']}}: skipped (online)")
            continue
        out = run_tool(session, call["tool"], call["args"])
        same = out.digest == call["result_sha256"]
        mismatches += (not same) and call["replayable"]
        print(f"#{{call['seq']}} {{call['tool']}}: "
              f"{{'identical' if same else 'DIFFERENT'}} result "
              f"({{'error' if out.error else 'ok'}})")
    print("all replayable calls reproduced" if not mismatches else
          f"{{mismatches}} call(s) differ - check data and pre-processing")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
'''


def export_script(log, processing_description="not recorded"):
    """Python source that replays the logged calls through ``run_tool``."""
    calls = [{k: e[k] for k in ("seq", "tool", "args", "replayable",
                                "result_sha256")} for e in log.entries
             if not e["error"]]
    return SCRIPT_HEADER.format(
        when=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        software=log.software, toolset=TOOLSET_VERSION,
        processing=processing_description,
        calls=pprint.pformat(calls, width=90, sort_dicts=True))
