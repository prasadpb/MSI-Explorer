"""Chat window for the analysis agent (thin GUI over ``msi_explorer.llm``).

Nothing is added to the viewer and no data are modified. The window shows
every tool call with its arguments and result summary, keeps the privacy
mode visible, and exports a replayable script and the transcript.
"""
import html
import json
import os
import threading
import time

from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .llm import log as llog
from .llm.agent import Agent
from .llm.providers import (DEFAULT_LOCAL_MODEL, DEFAULT_LOCAL_URL,
                            DEFAULT_MODEL, AnthropicProvider,
                            OpenAICompatProvider, ProviderUnavailable,
                            is_local_url)
from .llm.session import AnalysisSession

BANNER_SUMMARY = ("Privacy: summaries only - metadata, counts, m/z, ppm and "
                  "descriptors are sent to the model; no spectra, no pixel "
                  "data, no file names.")
BANNER_EXCERPT = ("Privacy: summaries plus small image excerpts that you "
                  "approve one by one.")
BANNER_LOCAL = ("Privacy: local model on this computer - nothing is sent "
                "over the internet (the model still sees summaries only).")
BANNER_REMOTE = ("Privacy: summaries are sent to the model server you "
                 "entered (not this computer). Check that you are allowed "
                 "to do this with your data.")
PROVIDERS = ["Anthropic API", "Local / OpenAI-compatible server (Ollama)"]
INTRO = ("Ask for analyses in plain language, e.g. \"summarize the "
         "dataset\", \"extract ions 328.9 and 385.1 and classify their "
         "spatial patterns\", \"segment into 4 clusters\". The assistant can "
         "only call the listed tools, cannot change your data, and its "
         "answers should be checked against the tool results shown here.")


@thread_worker(ignore_errors=True)
def _run_agent(agent, text):
    for event in agent.run_turn(text):
        yield event


def default_provider(api_key, model, base_url=None):
    if base_url:
        return OpenAICompatProvider(base_url=base_url, model=model,
                                    api_key=api_key or None)
    return AnthropicProvider(api_key=api_key or None, model=model)


class ChatWindow(QWidget):
    """
    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ``ms_object``
    provider_factory : callable(api_key, model) -> provider, optional
        injectable for tests
    """

    approval_requested = Signal(str)

    def __init__(self, selection, provider_factory=None):
        super().__init__()
        self.selection = selection
        self.provider_factory = provider_factory or default_provider
        self.agent = None
        self.session = None
        self.transcript = []
        self._worker = None
        self._approved = None
        self._approval_event = threading.Event()
        self.setWindowTitle("Chat agent (analysis assistant)")
        self.resize(900, 700)
        self.setLayout(QVBoxLayout())

        self.banner = QLabel(BANNER_SUMMARY)
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("font-weight: bold;")
        self.layout().addWidget(self.banner)

        form = QFormLayout()
        self.provider_box = QComboBox()
        self.provider_box.addItems(PROVIDERS)
        form.addRow("Provider", self.provider_box)
        self.model = QLineEdit(DEFAULT_MODEL)
        form.addRow("Model", self.model)
        self.url = QLineEdit(DEFAULT_LOCAL_URL)
        form.addRow("Server URL", self.url)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.have_env_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        self.env_key_label = QLabel("from ANTHROPIC_API_KEY")
        form.addRow("API key", self.key)
        form.addRow("API key ", self.env_key_label)
        self._form = form
        self.layout().addLayout(form)
        self.provider_box.currentIndexChanged.connect(self._provider_changed)
        self.url.textChanged.connect(self._update_banner)

        self.allow_online = QCheckBox(
            "Allow online database queries (sends only masses, formulas, "
            "adducts)")
        self.allow_excerpts = QCheckBox(
            "Allow small ion-image excerpts (shown to you before sending)")
        self.allow_excerpts.toggled.connect(self._update_banner)
        self.layout().addWidget(self.allow_online)
        self.layout().addWidget(self.allow_excerpts)
        self._provider_changed()

        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.layout().addWidget(self.view, 1)
        self._append(f"<i>{html.escape(INTRO)}</i>")

        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Ask a question (Ctrl+Enter to send)")
        self.input.setMaximumHeight(90)
        self.layout().addWidget(self.input)

        row = QHBoxLayout()
        self.btn_send = QPushButton("Send")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_new = QPushButton("New conversation")
        self.btn_script = QPushButton("Export session script")
        self.btn_transcript = QPushButton("Export transcript + log")
        for b in (self.btn_send, self.btn_stop, self.btn_new,
                  self.btn_script, self.btn_transcript):
            row.addWidget(b)
        self.layout().addLayout(row)
        self.status = QLabel("")
        self.layout().addWidget(self.status)

        self.btn_send.clicked.connect(self.send)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_new.clicked.connect(self.new_conversation)
        self.btn_script.clicked.connect(self.export_script)
        self.btn_transcript.clicked.connect(self.export_transcript)
        self.approval_requested.connect(self._ask_approval)

    # -- helpers ---------------------------------------------------------
    @property
    def is_local_provider(self):
        return self.provider_box.currentIndex() == 1

    def _show_row(self, widget, visible):
        widget.setVisible(visible)
        label = self._form.labelForField(widget)
        if label is not None:
            label.setVisible(visible)

    def _provider_changed(self):
        local = self.is_local_provider
        cur = self.model.text().strip()
        if local and cur in ("", DEFAULT_MODEL):
            self.model.setText(DEFAULT_LOCAL_MODEL)
        elif not local and cur in ("", DEFAULT_LOCAL_MODEL):
            self.model.setText(DEFAULT_MODEL)
        self._show_row(self.url, local)
        use_env = (not local) and self.have_env_key
        self._show_row(self.key, not use_env)
        self._show_row(self.env_key_label, use_env)
        self.key.setPlaceholderText(
            "API key (optional; kept in memory only)" if local
            else "API key (kept in memory only)")
        self._update_banner()

    def _update_banner(self):
        excerpts = self.allow_excerpts.isChecked()
        if self.is_local_provider:
            where = (BANNER_LOCAL if is_local_url(self.url.text().strip())
                     else BANNER_REMOTE)
            self.banner.setText(where + (
                " Image excerpts that you approve one by one may be sent."
                if excerpts else ""))
        else:
            self.banner.setText(BANNER_EXCERPT if excerpts
                                else BANNER_SUMMARY)

    def _append(self, markup):
        self.view.append(markup)

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and event.modifiers() & Qt.ControlModifier):
            self.send()
        else:
            super().keyPressEvent(event)

    def _approve_blocking(self, preview):
        """called from the worker thread; asks the user in the GUI thread"""
        self._approval_event.clear()
        self._approved = False
        self.approval_requested.emit(preview)
        self._approval_event.wait(timeout=300)
        return bool(self._approved)

    def _ask_approval(self, preview):
        r = QMessageBox.question(
            self, "Send image excerpt?",
            preview + "\n\nSend it to the model?")
        self._approved = r == QMessageBox.Yes
        self._approval_event.set()

    def _ensure_agent(self):
        ms = getattr(self.selection, "ms_object", None)
        if ms is None:
            raise ProviderUnavailable("Load an imzML file first.")
        if self.agent is not None and self.session.ms is ms:
            return
        if self.agent is not None:           # another dataset was loaded
            self.new_conversation()
            self._append("<i>A new dataset is loaded: starting a new "
                         "conversation.</i>")
        key = self.key.text().strip()
        if self.is_local_provider:
            provider = self.provider_factory(
                key, self.model.text().strip() or DEFAULT_LOCAL_MODEL,
                base_url=self.url.text().strip())
        else:
            provider = self.provider_factory(
                key, self.model.text().strip() or DEFAULT_MODEL)
        self.session = AnalysisSession(ms, approve=self._approve_blocking)
        self.agent = Agent(self.session, provider)
        self.key.clear()                      # the SDK client holds it now

    # -- actions ---------------------------------------------------------
    def send(self):
        text = self.input.toPlainText().strip()
        if not text or self._worker is not None:
            return
        try:
            self._ensure_agent()
        except ProviderUnavailable as exc:
            self._append("<span style='color:#b00'>"
                         f"{html.escape(str(exc))}</span>")
            return
        self.session.allow_online = self.allow_online.isChecked()
        self.session.allow_excerpts = self.allow_excerpts.isChecked()
        self.input.clear()
        self.btn_send.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status.setText("Working ...")
        worker = _run_agent(self.agent, text)
        worker.yielded.connect(self._on_event)
        worker.errored.connect(self._on_error)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start()

    def stop(self):
        if self.agent is not None:
            self.agent.stop()
            self.status.setText("Stopping after the current step ...")

    def new_conversation(self):
        if self._worker is not None:
            return
        self.agent = None
        self.session = None
        self.transcript = []
        self.view.clear()
        self._append(f"<i>{html.escape(INTRO)}</i>")

    def _on_error(self, exc):
        self._append("<span style='color:#b00'>Error: "
                     f"{html.escape(str(exc))}</span>")

    def _on_finished(self):
        self._worker = None
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status.setText("")

    def _on_event(self, ev):
        self.transcript.append(ev)
        t = ev["type"]
        if t == "user":
            self._append(f"<p><b>You:</b> {html.escape(ev['text'])}</p>")
        elif t == "text":
            body = html.escape(ev["text"]).replace("\n", "<br>")
            self._append(f"<p><b>Assistant:</b><br>{body}</p>")
        elif t == "tool_call":
            args = html.escape(json.dumps(ev["args"], sort_keys=True))
            self._append("<p style='color:#555'>&#9654; "
                         f"<b>{html.escape(ev['name'])}</b> {args}</p>")
        elif t == "tool_result":
            short = html.escape(json.dumps(ev["result"], sort_keys=True)[:700])
            colour = "#b00" if ev["error"] else "#555"
            self._append(f"<p style='color:{colour}'>&#9664; result: "
                         f"{short}</p>")
        elif t == "warning":
            self._append("<p style='color:#c60'><b>&#9888; "
                         f"{html.escape(ev['text'])}</b></p>")

    # -- export ----------------------------------------------------------
    def _processing_text(self):
        ms = self.selection.ms_object
        steps = getattr(ms, "processing_log", [])
        return " -> ".join(e["step"] for e in steps) or "none"

    def export_script(self):
        if self.agent is None or not self.agent.log.entries:
            QMessageBox.information(self, "Nothing to export",
                                    "No tool calls yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export session script", "replay_session.py",
            "Python (*.py)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(llog.export_script(self.agent.log,
                                           self._processing_text()))

    def export_transcript(self):
        if self.agent is None:
            QMessageBox.information(self, "Nothing to export",
                                    "No conversation yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export transcript and log", "agent_session.json",
            "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"exported_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "transcript": self.transcript,
                    "tool_log": self.agent.log.entries}, f, indent=1,
                    default=str)
