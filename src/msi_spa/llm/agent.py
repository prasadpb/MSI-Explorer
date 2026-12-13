"""The agent loop: model -> tool calls -> sanitized results -> model."""
import json

from .grounding import check_numbers
from .log import ToolLog
from .system_prompt import SYSTEM_PROMPT
from .tools import run_tool, tool_specs


class Agent:
    """Conversation with one provider over one ``AnalysisSession``.

    ``run_turn`` is a generator of event dicts so a GUI can stream them:
    ``user``, ``tool_call``, ``tool_result``, ``text``, ``warning`` and a
    final ``done`` (``reason``: end_turn, max_steps, stopped, error).
    """

    def __init__(self, session, provider, max_steps=8, system=SYSTEM_PROMPT,
                 log=None):
        self.session = session
        self.provider = provider
        self.max_steps = int(max_steps)
        self.system = system
        self.log = log if log is not None else ToolLog(
            model_name=getattr(provider, "model", ""))
        self.messages = []
        self.evidence = []          # tool results seen in this conversation
        self.user_texts = []
        self._stop = False

    def stop(self):
        """Request a stop; honoured between steps and before each tool."""
        self._stop = True

    def _scrub(self, text):
        scrub = getattr(self.provider, "scrub", None)
        return scrub(text) if scrub else str(text)

    def run_turn(self, user_text):
        self._stop = False
        self.user_texts.append(user_text)
        self.messages.append({"role": "user",
                              "content": [{"type": "text",
                                           "text": user_text}]})
        yield {"type": "user", "text": user_text}
        turn_text = []
        for _ in range(self.max_steps):
            if self._stop:
                yield {"type": "done", "reason": "stopped"}
                return
            try:
                resp = self.provider.complete(self.system, self.messages,
                                              tool_specs())
            except Exception as exc:
                yield {"type": "warning", "text": "The model request "
                       f"failed: {self._scrub(exc)}"}
                yield {"type": "done", "reason": "error"}
                return
            content = resp.get("content", [])
            self.messages.append({"role": "assistant", "content": content})
            calls = [b for b in content if b.get("type") == "tool_use"]
            for b in content:
                if b.get("type") == "text" and b.get("text"):
                    turn_text.append(b["text"])
                    yield {"type": "text", "text": b["text"]}
            if not calls:
                bad = check_numbers("\n".join(turn_text), self.evidence,
                                    self.user_texts)
                if bad:
                    yield {"type": "warning", "ungrounded": bad,
                           "text": "Numbers in this answer that no tool "
                                   "returned and you did not give: "
                                   + ", ".join(bad) + ". Verify them before "
                                   "use."}
                yield {"type": "done", "reason": "end_turn",
                       "ungrounded": bad}
                return
            results = []
            for c in calls:
                yield {"type": "tool_call", "id": c["id"], "name": c["name"],
                       "args": c.get("input", {})}
                if self._stop:
                    res = {"error": "cancelled by the user"}
                    is_err = True
                else:
                    out = run_tool(self.session, c["name"],
                                   c.get("input", {}))
                    self.log.append(out)
                    res, is_err = out.result, out.error
                self.evidence.append(res)
                yield {"type": "tool_result", "id": c["id"],
                       "name": c["name"], "result": res, "error": is_err}
                results.append({"type": "tool_result",
                                "tool_use_id": c["id"],
                                "content": json.dumps(res, sort_keys=True),
                                "is_error": is_err})
            self.messages.append({"role": "user", "content": results})
        yield {"type": "warning", "text": f"Stopped after {self.max_steps} "
               "model steps; ask again to continue."}
        yield {"type": "done", "reason": "max_steps"}
