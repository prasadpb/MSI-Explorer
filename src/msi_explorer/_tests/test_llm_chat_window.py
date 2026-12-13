import json
import time
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("napari")
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from msi_explorer._chat_window import (BANNER_EXCERPT, BANNER_SUMMARY,  # noqa
                                       ChatWindow)
from msi_explorer.llm.providers import FakeProvider, call, say  # noqa: E402

from .llm_fixtures import MZ_ALL, ms  # noqa: E402,F401


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, win, timeout=60):
    t = time.time()
    while win._worker is not None and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(10):
        app.processEvents()
    assert win._worker is None


def make(ms, script, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    prov = FakeProvider(script)
    win = ChatWindow(NS(ms_object=ms),
                     provider_factory=lambda key, model: prov)
    return win, prov


def test_conversation_transcript_and_privacy_banner(app, ms, monkeypatch):
    win, prov = make(ms, [
        call("ion_image_stats", mz=MZ_ALL),
        say("Observation: the ion covers the whole tissue."),
    ], monkeypatch)
    assert win.banner.text() == BANNER_SUMMARY
    win.allow_excerpts.setChecked(True)
    assert win.banner.text() == BANNER_EXCERPT
    win.allow_excerpts.setChecked(False)
    win.input.setPlainText("how much of the tissue shows the ion?")
    win.send()
    assert not win.btn_send.isEnabled() and win.btn_stop.isEnabled()
    wait(app, win)
    html = win.view.toPlainText()
    assert "You: how much of the tissue" in html
    assert "ion_image_stats" in html and "Assistant:" in html
    assert [e["type"] for e in win.transcript] == [
        "user", "tool_call", "tool_result", "text", "done"]
    assert win.btn_send.isEnabled() and not win.btn_stop.isEnabled()
    assert win.session.allow_online is False


def test_online_checkbox_reaches_session_and_key_is_cleared(app, ms,
                                                             monkeypatch):
    win, _ = make(ms, [say("ok")], monkeypatch)
    win.allow_online.setChecked(True)
    win.key.setText("sk-secret")
    win.input.setPlainText("hello")
    win.send()
    wait(app, win)
    assert win.session.allow_online is True
    assert win.key.text() == ""                  # not kept in the widget
    assert "sk-secret" not in json.dumps(win.transcript)


def test_missing_package_or_key_is_explained(app, ms, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import sys
    monkeypatch.setitem(sys.modules, "anthropic", None)
    win = ChatWindow(NS(ms_object=ms))           # default provider factory
    win.input.setPlainText("hi")
    win.send()
    assert "pip install" in win.view.toPlainText()
    assert win._worker is None


def test_excerpt_approval_dialog_is_asked_in_gui_thread(app, ms, monkeypatch):
    win, prov = make(ms, [
        call("targeted_extract", mz_values=[MZ_ALL]),
        call("ion_image_excerpt", result_id="targeted:1", size=8),
        say("done"),
    ], monkeypatch)
    win.allow_excerpts.setChecked(True)
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    win.input.setPlainText("show me the image")
    win.send()
    wait(app, win)
    assert asked and "block-averaged crop" in asked[0]
    res = [e for e in win.transcript if e["type"] == "tool_result"][-1]
    assert res["error"] and "declined" in res["result"]["error"]


def test_exports(app, ms, monkeypatch, tmp_path):
    win, _ = make(ms, [call("dataset_summary"), say("done")], monkeypatch)
    win.input.setPlainText("summary")
    win.send()
    wait(app, win)
    script, transcript = tmp_path / "r.py", tmp_path / "t.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(script), ""))
    win.export_script()
    compile(script.read_text(), "r.py", "exec")
    assert "dataset_summary" in script.read_text()
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(transcript), ""))
    win.export_transcript()
    data = json.loads(transcript.read_text())
    assert data["tool_log"][0]["tool"] == "dataset_summary"
    assert any(e["type"] == "text" for e in data["transcript"])


def test_new_dataset_starts_new_conversation(app, ms, monkeypatch):
    from msi_explorer._cli import EXAMPLE
    from msi_explorer._maldi_ms_data import Maldi_MS

    win, _ = make(ms, [say("a")], monkeypatch)
    win.input.setPlainText("one")
    win.send()
    wait(app, win)
    first = win.agent
    win.provider_factory = lambda k, m: FakeProvider([say("b")])
    win.selection.ms_object = Maldi_MS(EXAMPLE)          # another dataset
    win.input.setPlainText("two")
    win.send()
    wait(app, win)
    assert win.agent is not first and win.session.ms is win.selection.ms_object
    assert "starting a new conversation" in win.view.toPlainText()


def test_local_provider_selection_banner_and_factory(app, ms, monkeypatch):
    from msi_explorer._chat_window import (BANNER_LOCAL, BANNER_REMOTE,
                                           DEFAULT_LOCAL_MODEL)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    seen = {}

    def factory(key, model, base_url=None):
        seen.update(key=key, model=model, base_url=base_url)
        return FakeProvider([say("ok")])

    win = ChatWindow(NS(ms_object=ms), provider_factory=factory)
    win.provider_box.setCurrentIndex(1)
    assert win.model.text() == DEFAULT_LOCAL_MODEL
    assert win.banner.text().startswith(BANNER_LOCAL)
    win.url.setText("https://gateway.example.org/v1")
    assert win.banner.text().startswith(BANNER_REMOTE)
    win.url.setText("http://localhost:11434/v1")
    win.allow_excerpts.setChecked(True)
    assert "excerpts" in win.banner.text()
    win.input.setPlainText("hi")
    win.send()
    wait(app, win)
    assert seen == {"key": "", "model": DEFAULT_LOCAL_MODEL,
                    "base_url": "http://localhost:11434/v1"}
    win.provider_box.setCurrentIndex(0)           # back to Anthropic
    assert win.model.text() != DEFAULT_LOCAL_MODEL
    assert win.banner.text() == BANNER_EXCERPT


def test_help_tooltips_and_connection_test(app, ms, monkeypatch):
    import msi_explorer._chat_window as cw
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    win = ChatWindow(NS(ms_object=ms))
    assert "console.anthropic.com" in win.hint.text()
    assert "sk-ant" in win.key.toolTip()
    win.provider_box.setCurrentIndex(1)
    assert "ollama pull" in win.hint.text()
    assert "ollama list" in win.model.toolTip()
    assert "11434" in win.url.toolTip() and win.url.placeholderText()
    monkeypatch.setattr(cw, "list_models", lambda url, key=None: ["a:1b"])
    win.test_connection()
    text = win.view.toPlainText()
    assert "Server reachable. Models: a:1b" in text
    assert "not in the list" in text            # qwen2.5:14b is not offered

    def boom(url, key=None):
        raise RuntimeError("cannot reach the model server")
    monkeypatch.setattr(cw, "list_models", boom)
    win.test_connection()
    assert "Connection test failed: cannot reach" in win.view.toPlainText()
