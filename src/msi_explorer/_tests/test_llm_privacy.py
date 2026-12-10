import json

import numpy as np

from msi_explorer.llm import tools
from msi_explorer.llm.privacy import contains_array_like, sanitize

from .llm_fixtures import MZ_ALL, MZ_CORE, MZ_RIM, ms, session  # noqa: F401


def test_arrays_and_long_lists_are_summarised():
    big = np.arange(10_000, dtype=float)
    out = sanitize({"image": big.reshape(100, 100), "mz": list(range(500)),
                    "small": [1, 2, 3], "scalar": np.float32(1.5),
                    "nan": float("nan"), "s": "x" * 5000})
    assert out["image"]["_array_omitted"] == [100, 100]
    assert out["image"]["max"] == 9999.0
    assert out["mz"]["_list_omitted"] == 500
    assert out["small"] == [1, 2, 3] and out["scalar"] == 1.5
    assert out["nan"] is None and len(out["s"]) == 2000
    assert not contains_array_like(out)
    json.dumps(out)


def test_size_cap_truncates_and_says_so():
    rows = [{"name": f"ion{i}", "x": i, "text": "t" * 80} for i in range(2000)]
    out = sanitize({"rows": rows})
    assert len(json.dumps(out)) <= 20_000
    assert out["_truncated_lists"]["rows"] > 0


def test_excerpt_arrays_only_with_explicit_permission():
    a = np.ones((16, 16))                      # 256 values
    assert "_array_omitted" in sanitize({"a": a})["a"]
    assert sanitize({"a": a}, allow_array=True)["a"][0][0] == 1.0


def test_canary_never_leaves_any_tool(session):
    """A planted canary array in stored objects must not appear in results."""
    canary = 123456.789
    t = tools.run_tool(session, "targeted_extract",
                       {"mz_values": [MZ_CORE, MZ_RIM, MZ_ALL, 320, 330, 340,
                                      350, 360, 370, 380]})
    stored = session.get(t.result["result_id"], "targeted").obj
    stored["images"][0][0, 0] = canary
    stored["images"][:, 0, 0] += canary
    seg = tools.run_tool(session, "segment", {"k": 2})
    session.get(seg.result["result_id"]).obj.labels[0, 0] = 1
    outs = [
        t, seg,
        tools.run_tool(session, "spatial_patterns",
                       {"targeted_id": t.result["result_id"], "top_n": 10}),
        tools.run_tool(session, "describe_result",
                       {"result_id": t.result["result_id"]}),
        tools.run_tool(session, "list_results", {}),
        tools.run_tool(session, "dataset_summary", {}),
        tools.run_tool(session, "ion_image_stats", {"mz": MZ_ALL}),
    ]
    for o in outs:
        assert not o.error, (o.tool, o.result)
        blob = json.dumps(o.result)
        assert not contains_array_like(o.result)
        assert len(blob) <= 20_000
        assert "123456.789" not in blob
