"""Manual smoke test of the agent against the real API (uses YOUR key).

    set ANTHROPIC_API_KEY=...   (Windows)   /   export ANTHROPIC_API_KEY=...
    python tools/agent_smoke.py path/to/data.imzML ["your question"]

Prints every tool call and the final answer, then the replayable log. Online
database queries and image excerpts stay disabled.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from msi_explorer._maldi_ms_data import Maldi_MS  # noqa: E402
from msi_explorer.llm.agent import Agent  # noqa: E402
from msi_explorer.llm.providers import AnthropicProvider  # noqa: E402
from msi_explorer.llm.session import AnalysisSession  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    question = (sys.argv[2] if len(sys.argv) > 2 else
                "Summarize the dataset and its pre-processing, then segment "
                "it into 3 clusters (seed 0) and list the marker m/z.")
    agent = Agent(AnalysisSession(Maldi_MS(sys.argv[1])), AnthropicProvider())
    for ev in agent.run_turn(question):
        t = ev["type"]
        if t == "tool_call":
            print(f"> {ev['name']} {ev['args']}")
        elif t == "tool_result":
            print(f"< {str(ev['result'])[:300]}")
        elif t in ("text", "warning"):
            print(f"[{t}] {ev['text']}")
        elif t == "done":
            print("done:", ev["reason"])
    print("\nTool log:\n" + agent.log.to_jsonl())
    return 0


if __name__ == "__main__":
    sys.exit(main())
