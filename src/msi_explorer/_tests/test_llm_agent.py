import json

import numpy as np
import pytest

from msi_explorer.llm import grounding
from msi_explorer.llm.agent import Agent
from msi_explorer.llm.providers import (AnthropicProvider, FakeProvider,
                                        OpenAICompatProvider,
                                        ProviderUnavailable, call, calls,
                                        is_local_url, say)
from msi_explorer.llm.system_prompt import SYSTEM_PROMPT

from .llm_fixtures import MZ_ALL, MZ_CORE, MZ_RIM, ms, session  # noqa: F401


def run(agent, text):
    return list(agent.run_turn(text))


def kinds(events):
    return [e["type"] for e in events]


def test_multi_step_chain_and_logging(session):
    prov = FakeProvider([
        call("targeted_extract", "I will extract the ions.",
             mz_values=[MZ_CORE, MZ_RIM, MZ_ALL], tolerance=5),
        call("segment", k=2, seed=7),
        say("Observation: 3 images extracted and 2 segments formed."),
    ])
    agent = Agent(session, prov)
    ev = run(agent, "extract and segment")
    assert kinds(ev) == ["user", "text", "tool_call", "tool_result",
                         "tool_call", "tool_result", "text", "done"]
    assert ev[-1]["reason"] == "end_turn" and not ev[-1]["ungrounded"]
    assert [e["tool"] for e in agent.log.entries] == ["targeted_extract",
                                                      "segment"]
    assert agent.log.entries[1]["args"]["seed"] == 7
    # tool results were fed back as tool_result blocks
    last = prov.requests[-1]["messages"][-1]
    assert last["role"] == "user" and last["content"][0]["type"] == "tool_result"
    assert prov.requests[0]["system"] == SYSTEM_PROMPT
    assert len(prov.requests[0]["tools"]) == 15


def test_parallel_calls_and_unknown_tool_recovery(session):
    prov = FakeProvider([
        calls(("no_such_tool", {}), ("dataset_summary", {})),
        say("The first tool does not exist; the summary is available."),
    ])
    ev = run(Agent(session, prov), "go")
    res = [e for e in ev if e["type"] == "tool_result"]
    assert res[0]["error"] and not res[1]["error"]
    sent = prov.requests[1]["messages"][-1]["content"]
    assert len(sent) == 2 and sent[0]["is_error"] is True


def test_step_cap(session):
    prov = FakeProvider([call("list_results")] * 20)
    ev = run(Agent(session, prov, max_steps=3), "loop")
    assert ev[-1] == {"type": "done", "reason": "max_steps"}
    assert kinds(ev).count("tool_call") == 3


def test_stop_between_steps_cancels_pending_tools(session):
    agent = Agent(session, FakeProvider([
        calls(("list_results", {}), ("dataset_summary", {})),
        say("never reached")]))
    ev = []
    for e in agent.run_turn("go"):
        ev.append(e)
        if e["type"] == "tool_result":
            agent.stop()
    done = ev[-1]
    assert done["reason"] == "stopped"
    results = [e for e in ev if e["type"] == "tool_result"]
    assert results[1]["result"] == {"error": "cancelled by the user"}
    # the next turn must still be well formed (every tool_use answered)
    assert len(agent.messages[-1]["content"]) == 2


def test_provider_failure_is_reported_not_swallowed(session):
    agent = Agent(session, FakeProvider([RuntimeError("503 overloaded")]))
    ev = run(agent, "hi")
    assert ev[-2]["type"] == "warning" and "503" in ev[-2]["text"]
    assert ev[-1]["reason"] == "error"


def test_invented_numbers_are_flagged(session):
    prov = FakeProvider([
        call("ion_image_stats", mz=MZ_ALL),
        say("Observation: coverage is 1.000 and the total intensity is "
            "98765.43 across 140 pixels."),
    ])
    ev = run(Agent(session, prov), "stats?")
    w = [e for e in ev if e["type"] == "warning"]
    assert w and "98765.43" in w[0]["ungrounded"]
    assert "140" not in w[0]["ungrounded"]       # pixel count came from a tool
    assert "1.000" not in w[0]["ungrounded"]


def test_privacy_canary_never_sent_to_provider(session):
    canary = 4242424.242
    prov = FakeProvider([
        call("targeted_extract", mz_values=[MZ_ALL, MZ_CORE]),
        call("describe_result", result_id="targeted:1"),
        say("done"),
    ])
    agent = Agent(session, prov)
    gen = agent.run_turn("go")
    for e in gen:
        if e["type"] == "tool_result" and e["name"] == "targeted_extract":
            session.get("targeted:1").obj["images"][:] = canary
    sent = json.dumps(prov.requests)
    assert "4242424" not in sent
    # no image-sized numeric list anywhere in the outgoing messages
    for r in prov.requests:
        for m in r["messages"]:
            for b in m["content"]:
                if b["type"] == "tool_result":
                    assert len(b["content"]) <= 20_500


def test_key_sentinel_never_in_log_or_messages(session):
    key = "sk-ant-SENTINEL-123"
    prov = FakeProvider([RuntimeError(f"auth failed for {key}")])
    prov.scrub = lambda t: str(t).replace(key, "***")
    agent = Agent(session, prov)
    ev = run(agent, "hi")
    blob = json.dumps(ev) + agent.log.to_jsonl() + json.dumps(agent.messages)
    assert key not in blob and "***" in blob


# -- grounding unit tests ----------------------------------------------
@pytest.mark.parametrize("text,bad", [
    ("m/z 419.2792 at 0.4 ppm", []),
    ("the error was 0.40 ppm", []),                        # rounding ok
    ("coverage 52 % of pixels", []),                       # 0.52 as percent
    ("C25H38O5 [M+H]+ gives 3 candidates", []),            # formula digits
    ("1. first\n2. second", []),                           # list numbering
    ("r = 0.97 and 1,234 pixels", ["0.97"]),               # invented
    ("total 98765.43", ["98765.43"]),
])
def test_grounding_cases(text, bad):
    evidence = [{"mz": 419.2792, "ppm": 0.4, "coverage": 0.523,
                 "pixels": 1234, "candidates": [1, 2, 3]}]
    assert grounding.check_numbers(text, evidence, ["I loaded 140 pixels"]) \
        == bad


def test_user_numbers_are_accepted():
    assert grounding.check_numbers("use 5.5 ppm", [], ["tolerance 5.5 ppm"]) \
        == []


# -- provider --------------------------------------------------------------
class StubClient:
    class messages:
        calls = []

        @classmethod
        def create(cls, **kw):
            cls.calls.append(kw)

            class R:
                content = [type("B", (), {"type": "text", "text": "hi"})(),
                           type("B", (), {"type": "tool_use", "id": "t1",
                                          "name": "list_results",
                                          "input": {}})()]
                stop_reason = "tool_use"
            return R()


def test_anthropic_provider_request_and_parsing():
    p = AnthropicProvider(client=StubClient, model="m-1", max_tokens=123)
    out = p.complete("sys", [{"role": "user", "content": []}], [{"name": "x"}])
    kw = StubClient.messages.calls[-1]
    assert kw["model"] == "m-1" and kw["max_tokens"] == 123
    assert kw["system"] == "sys" and kw["tools"] == [{"name": "x"}]
    assert out["content"][1] == {"type": "tool_use", "id": "t1",
                                 "name": "list_results", "input": {}}
    assert out["stop_reason"] == "tool_use"


def test_anthropic_provider_needs_package_and_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import sys
    monkeypatch.setitem(sys.modules, "anthropic", None)     # not installed
    with pytest.raises(ProviderUnavailable, match="pip install"):
        AnthropicProvider()
    fake = type(sys)("anthropic")
    fake.Anthropic = lambda **kw: StubClient
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    with pytest.raises(ProviderUnavailable, match="API key"):
        AnthropicProvider()
    p = AnthropicProvider(api_key="sk-SECRET-1")
    assert "sk-SECRET-1" not in p.scrub("failed with sk-SECRET-1")


def test_system_prompt_wording():
    low = SYSTEM_PROMPT.lower()
    assert "putative" in low and "msi level 3-4" in low
    assert "never write that a compound was" in low
    assert "observation" in low and "interpretation" in low


# ---- OpenAI-compatible / Ollama provider (stub transport, no network) ----
class Transport:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __call__(self, url, payload, headers, timeout):
        import copy
        self.sent.append((url, copy.deepcopy(payload), dict(headers)))
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def _msg(content=None, tool_calls=None, finish="stop"):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"choices": [{"message": m, "finish_reason": finish}]}


def test_openai_compat_request_shape_and_message_conversion():
    t = Transport(_msg("done"))
    p = OpenAICompatProvider(base_url="http://localhost:11434/v1/",
                             model="m", transport=t)
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "c1", "name": "list_results",
             "input": {"a": 1}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "{}",
             "is_error": False}]},
    ]
    tools = [{"name": "list_results", "description": "d",
              "input_schema": {"type": "object", "properties": {}}}]
    out = p.complete("SYS", msgs, tools)
    url, payload, headers = t.sent[0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert headers == {}                      # no key for local servers
    assert payload["messages"][0] == {"role": "system", "content": "SYS"}
    assert payload["messages"][1] == {"role": "user", "content": "hi"}
    a = payload["messages"][2]
    assert a["content"] == "calling" and a["tool_calls"][0]["id"] == "c1"
    assert json.loads(a["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert payload["messages"][3] == {"role": "tool", "tool_call_id": "c1",
                                      "content": "{}"}
    assert payload["tools"][0]["function"]["parameters"] == tools[0][
        "input_schema"]
    assert payload["temperature"] == 0.0 and payload["stream"] is False
    assert out == {"content": [{"type": "text", "text": "done"}],
                   "stop_reason": "end_turn"}


def test_openai_compat_parses_tool_calls_and_bad_arguments():
    t = Transport(_msg(None, [
        {"id": "", "function": {"name": "top_peaks",
                                "arguments": '{"n": 3}'}},
        {"id": "x2", "function": {"name": "top_peaks",
                                  "arguments": "{not json"}},
        {"id": "x3", "function": {"name": "top_peaks",
                                  "arguments": {"n": 2}}},
    ], "tool_calls"), _msg("cut", finish="length"))
    p = OpenAICompatProvider(model="m", transport=t)
    out = p.complete("s", [{"role": "user", "content": "q"}], [])
    uses = out["content"]
    assert out["stop_reason"] == "tool_use"
    assert uses[0]["input"] == {"n": 3} and uses[0]["id"].startswith("call_")
    assert "_unparsed_arguments" in uses[1]["input"]
    assert uses[2]["input"] == {"n": 2}
    assert p.complete("s", [], [])["stop_reason"] == "max_tokens"


def test_openai_compat_errors_key_and_locality():
    p = OpenAICompatProvider(base_url="https://gw.example.org/v1",
                             api_key="gw-SECRET", transport=Transport(
                                 {"oops": 1}))
    assert not p.local and is_local_url("http://127.0.0.1:8000/v1")
    assert not is_local_url("https://gw.example.org/v1")
    with pytest.raises(RuntimeError, match="unexpected reply"):
        p.complete("s", [], [])
    assert "gw-SECRET" not in p.scrub("bad key gw-SECRET")
    t = Transport({"choices": [{"message": {"content": "x"}}]})
    p.complete.__self__._transport = t
    p.complete("s", [], [])
    assert t.sent[0][2] == {"Authorization": "Bearer gw-SECRET"}
    with pytest.raises(ProviderUnavailable, match="server address"):
        OpenAICompatProvider(base_url="")


def test_openai_compat_runs_the_agent_loop_end_to_end(session):
    t = Transport(
        _msg(None, [{"id": "c1", "function": {
            "name": "top_peaks", "arguments": '{"n": 2}'}}], "tool_calls"),
        _msg("Observation: see top_peaks."))
    agent = Agent(session, OpenAICompatProvider(model="m", transport=t))
    ev = list(agent.run_turn("what is most abundant?"))
    assert [e["type"] for e in ev] == ["user", "tool_call", "tool_result",
                                      "text", "done"]
    assert not ev[2]["error"]
    second = t.sent[1][1]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert "peaks" in second[-1]["content"]
    # privacy: nothing array-like went to the server
    assert len(json.dumps(t.sent[1][1])) < 30000


def test_list_models_parses_and_reports_errors():
    from msi_explorer.llm.providers import list_models
    seen = {}

    def getter(url, headers, timeout):
        seen.update(url=url, headers=headers)
        return {"data": [{"id": "qwen2.5:14b"}, {"id": "llama3.1:8b"}]}

    assert list_models("http://localhost:11434/v1/", getter=getter) == [
        "llama3.1:8b", "qwen2.5:14b"]
    assert seen == {"url": "http://localhost:11434/v1/models", "headers": {}}
    list_models("https://gw/v1", api_key="k", getter=getter)
    assert seen["headers"] == {"Authorization": "Bearer k"}
    with pytest.raises(RuntimeError, match="unexpected reply"):
        list_models("http://x/v1", getter=lambda *a: {"nope": 1})
