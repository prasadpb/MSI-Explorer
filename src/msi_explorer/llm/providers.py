"""Model providers. Messages use Anthropic-style content blocks:

``{"type": "text", "text": ...}``, ``{"type": "tool_use", "id", "name",
"input"}`` and (user side) ``{"type": "tool_result", "tool_use_id",
"content", "is_error"}``. ``complete`` returns
``{"content": [blocks], "stop_reason": str}``.
"""
import copy
import itertools
import json
import os

DEFAULT_MODEL = "claude-sonnet-5-5"


class ProviderUnavailable(Exception):
    """The provider cannot be used (package or key missing)."""


class AnthropicProvider:
    """Anthropic Messages API with tool use.

    The API key is only held by the SDK client (and, to scrub error text, in
    a private attribute); it is never logged or returned.
    """

    def __init__(self, api_key=None, model=DEFAULT_MODEL, max_tokens=2000,
                 client=None):
        self.model = model
        self.max_tokens = int(max_tokens)
        self._secret = None
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ProviderUnavailable(
                    "The 'anthropic' package is not installed. Install it "
                    "with:  pip install \"msi-explorer[llm]\"  (or  pip "
                    "install anthropic)") from exc
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ProviderUnavailable(
                    "No API key: set the ANTHROPIC_API_KEY environment "
                    "variable or enter a key in the chat window.")
            self._secret = key
            client = anthropic.Anthropic(api_key=key, max_retries=2)
        self._client = client

    def scrub(self, text):
        text = str(text)
        return text.replace(self._secret, "***") if self._secret else text

    @staticmethod
    def _field(obj, name, default=None):
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def complete(self, system, messages, tools):
        resp = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            tools=tools, messages=messages)
        content = []
        for b in self._field(resp, "content", []):
            kind = self._field(b, "type")
            if kind == "text":
                content.append({"type": "text", "text": self._field(b, "text")})
            elif kind == "tool_use":
                content.append({"type": "tool_use", "id": self._field(b, "id"),
                                "name": self._field(b, "name"),
                                "input": dict(self._field(b, "input") or {})})
        return {"content": content,
                "stop_reason": self._field(resp, "stop_reason")}


class FakeProvider:
    """Scripted provider for tests: ``script`` items are response dicts or
    callables ``f(system, messages, tools) -> response``. Requests are
    recorded (deep copies) in ``requests``."""

    model = "fake-model"

    def __init__(self, script):
        self._script = iter(script)
        self.requests = []

    def complete(self, system, messages, tools):
        self.requests.append({"system": system,
                              "messages": copy.deepcopy(messages),
                              "tools": copy.deepcopy(tools)})
        item = next(self._script)
        if isinstance(item, BaseException):
            raise item
        return item(system, messages, tools) if callable(item) else item

    def scrub(self, text):
        return str(text)


_ids = itertools.count(1)


def say(text):
    return {"content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn"}


def call(name, text=None, **inputs):
    blocks = []
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.append({"type": "tool_use", "id": f"toolu_{next(_ids):04d}",
                   "name": name, "input": inputs})
    return {"content": blocks, "stop_reason": "tool_use"}


def calls(*pairs):
    """one response with several tool calls: calls(("a", {...}), ...)"""
    return {"content": [{"type": "tool_use", "id": f"toolu_{next(_ids):04d}",
                         "name": n, "input": i} for n, i in pairs],
            "stop_reason": "tool_use"}


def dumps(obj):
    return json.dumps(obj, sort_keys=True, default=str)
