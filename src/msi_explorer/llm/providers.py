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
import urllib.error
import urllib.request
from urllib.parse import urlparse

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_LOCAL_URL = "http://localhost:11434/v1"      # Ollama
DEFAULT_LOCAL_MODEL = "qwen2.5:14b"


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


def is_local_url(url):
    """True if the server runs on this computer (nothing leaves it)."""
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _post_json(url, payload, headers, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} from the model server: "
                           f"{body}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"cannot reach the model server at {url}: {exc.reason}. Is "
            "it running (for Ollama: start the Ollama app, and "
            "'ollama pull <model>')?") from None


def _get_json(url, headers, timeout):
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} from {url}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"cannot reach the model server at {url}: {exc.reason}. Is it "
            "running (for Ollama: start the Ollama app)?") from None


def list_models(base_url, api_key=None, getter=None, timeout=5):
    """Model names offered by an OpenAI-compatible server (``GET /models``;
    for Ollama these are the models you pulled)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = (getter or _get_json)(base_url.rstrip("/") + "/models", headers,
                                 timeout)
    try:
        return sorted(str(m["id"]) for m in data["data"])
    except (KeyError, TypeError):
        raise RuntimeError("unexpected reply from the model server: "
                           + str(data)[:200]) from None


class OpenAICompatProvider:
    """Chat-completions servers with tool calling: Ollama, LM Studio, vLLM,
    institutional gateways. No extra package needed (standard library).

    Parameters
    ----------
    base_url : str
        e.g. ``http://localhost:11434/v1`` (Ollama). ``/chat/completions``
        is appended.
    api_key : str, optional
        only for gateways that need one (local servers do not); held in
        memory, sent as a Bearer header, scrubbed from error text.
    transport : callable(url, payload, headers, timeout) -> dict, optional
        injectable for tests
    """

    def __init__(self, base_url=DEFAULT_LOCAL_URL, model=DEFAULT_LOCAL_MODEL,
                 api_key=None, max_tokens=2000, temperature=0.0, timeout=600,
                 transport=None):
        if not base_url or not urlparse(base_url).scheme:
            raise ProviderUnavailable(
                "Enter the server address, e.g. " + DEFAULT_LOCAL_URL)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = timeout
        self.local = is_local_url(self.base_url)
        self._secret = api_key or None
        self._transport = transport or _post_json
        self._n = itertools.count(1)

    def scrub(self, text):
        text = str(text)
        return text.replace(self._secret, "***") if self._secret else text

    # -- format conversion ------------------------------------------------
    @staticmethod
    def to_openai_messages(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            blocks = m["content"]
            if isinstance(blocks, str):
                blocks = [{"type": "text", "text": blocks}]
            if m["role"] == "assistant":
                text = "\n".join(b["text"] for b in blocks
                                  if b["type"] == "text" and b.get("text"))
                msg = {"role": "assistant", "content": text or None}
                tcs = [{"id": b["id"], "type": "function",
                        "function": {"name": b["name"],
                                     "arguments": json.dumps(b["input"])}}
                       for b in blocks if b["type"] == "tool_use"]
                if tcs:
                    msg["tool_calls"] = tcs
                out.append(msg)
            else:
                for b in blocks:
                    if b["type"] == "tool_result":
                        out.append({"role": "tool",
                                    "tool_call_id": b["tool_use_id"],
                                    "content": str(b["content"])})
                texts = [b["text"] for b in blocks if b["type"] == "text"]
                if texts:
                    out.append({"role": "user", "content": "\n".join(texts)})
        return out

    @staticmethod
    def to_openai_tools(tools):
        return [{"type": "function",
                 "function": {"name": t["name"],
                              "description": t["description"],
                              "parameters": t["input_schema"]}}
                for t in tools]

    def complete(self, system, messages, tools):
        payload = {"model": self.model,
                   "messages": self.to_openai_messages(system, messages),
                   "tools": self.to_openai_tools(tools),
                   "max_tokens": self.max_tokens,
                   "temperature": self.temperature, "stream": False}
        headers = ({"Authorization": f"Bearer {self._secret}"}
                   if self._secret else {})
        resp = self._transport(self.base_url + "/chat/completions", payload,
                               headers, self.timeout)
        try:
            choice = resp["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("unexpected reply from the model server: "
                               + str(resp)[:200]) from None
        content = []
        if msg.get("content"):
            content.append({"type": "text", "text": msg["content"]})
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {"_unparsed_arguments": args[:200]}
            if not isinstance(args, dict):
                args = {"_unparsed_arguments": str(args)[:200]}
            content.append({"type": "tool_use",
                            "id": tc.get("id") or f"call_{next(self._n):04d}",
                            "name": fn.get("name", ""), "input": args})
        used = any(b["type"] == "tool_use" for b in content)
        reason = ("tool_use" if used else
                  "max_tokens" if choice.get("finish_reason") == "length"
                  else "end_turn")
        return {"content": content, "stop_reason": reason}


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
