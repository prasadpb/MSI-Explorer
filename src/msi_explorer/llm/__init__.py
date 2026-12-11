"""Tool-calling analysis agent (headless; no Qt/napari imports).

The agent can only call the tools in ``tools.py``, which wrap the existing
analysis functions. Everything it may state must come from tool results;
every call is logged and replayable (``log.export_script``).
"""
TOOLSET_VERSION = "3"
