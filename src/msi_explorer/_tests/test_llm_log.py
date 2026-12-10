import json
import os
import subprocess
import sys

from msi_explorer.llm import log as llog
from msi_explorer.llm import tools

from .llm_fixtures import MZ_ALL, MZ_CORE, MZ_RIM, ms, session  # noqa: F401

SENTINEL = "sk-test-SENTINEL-KEY"


def run_session(session, log):
    for name, args in [
        ("dataset_summary", {}),
        ("targeted_extract", {"mz_values": [MZ_CORE, MZ_RIM, MZ_ALL],
                              "tolerance": 5}),
        ("segment", {"k": 2, "seed": 1}),
        ("spatial_patterns", {"targeted_id": "targeted:1",
                              "segmentation_id": "segmentation:1",
                              "top_n": 5}),
        ("segment", {"k": 99}),                  # an error call
    ]:
        log.append(tools.run_tool(session, name, args))


def test_log_entries_are_complete_and_clean(session):
    log = llog.ToolLog(model_name="fake-model")
    run_session(session, log)
    text = log.to_jsonl()
    for e in log.entries:
        for key in ("seq", "time_utc", "tool", "args", "result_sha256",
                    "replayable", "software", "toolset", "model"):
            assert key in e
    assert log.entries[2]["args"]["seed"] == 1       # resolved, explicit
    assert log.entries[4]["error"]
    assert SENTINEL not in text
    again = llog.ToolLog.from_jsonl(text)
    assert again.entries == log.entries


def test_exported_script_reproduces_hashes_in_fresh_process(session, ms,
                                                            tmp_path):
    log = llog.ToolLog()
    run_session(session, log)
    src = llog.export_script(log, "none (acquired spectra)")
    compile(src, "replay.py", "exec")
    assert SENTINEL not in src
    imzml = ms.p.filename
    script = tmp_path / "replay.py"
    script.write_text(src.replace("path/to/your_file.imzML",
                                  str(imzml).replace("\\", "/")))
    env = dict(os.environ, PYTHONPATH=os.path.abspath("src"),
               QT_API="pyqt6")
    r = subprocess.run([sys.executable, str(script)], capture_output=True,
                       text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all replayable calls reproduced" in r.stdout
    assert r.stdout.count("identical") == 4          # the error call is not replayed
