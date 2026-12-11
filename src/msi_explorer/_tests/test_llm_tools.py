import numpy as np
import pytest

from msi_explorer._segmentation import segment
from msi_explorer._targeted import batch_ion_images
from msi_explorer.llm import tools
from msi_explorer.llm.privacy import contains_array_like

from .llm_fixtures import MZ_ALL, MZ_CORE, MZ_RIM, ms, session  # noqa: F401


def test_tool_specs_are_valid_and_cover_plan():
    specs = tools.tool_specs()
    names = {s["name"] for s in specs}
    assert {"dataset_summary", "processing_state", "ion_image_stats",
            "targeted_extract", "segment", "scan_k", "spatial_patterns",
            "colocalization", "annotate_mz", "list_results",
            "describe_result", "ion_image_excerpt", "top_peaks",
            "mass_error", "interferences"} == names
    for s in specs:
        assert s["input_schema"]["type"] == "object"
        # no tool accepts a path or file name
        for p in s["input_schema"]["properties"]:
            assert not any(w in p.lower() for w in ("path", "file", "dir"))


def test_dataset_summary_hides_file_names(session):
    out = tools.run_tool(session, "dataset_summary", {})
    assert not out.error
    blob = str(out.result).lower()
    assert "source file" not in blob and ".raw" not in blob
    assert out.result["processing"]["order_of_operations"].startswith("none")


def test_targeted_equals_direct_call(session):
    mzs = [MZ_CORE, MZ_RIM, MZ_ALL, 9999.0]
    out = tools.run_tool(session, "targeted_extract",
                         {"mz_values": mzs, "tolerance": 5})
    assert not out.error and out.result["skipped_outside_acquired_range"] == [
        9999.0]
    ref = batch_ion_images(session.spectra, session.coordinates, mzs[:3], 5,
                           "ppm", session.shape)
    stored = session.get(out.result["result_id"], "targeted").obj["images"]
    np.testing.assert_allclose(stored, ref)
    rows = {round(r["mz"], 4): r for r in out.result["rows"]}
    assert rows[round(MZ_ALL, 4)]["coverage"] == pytest.approx(1.0)
    assert 0.4 < rows[round(MZ_CORE, 4)]["coverage"] < 0.6
    assert not contains_array_like(out.result)
    assert "ppm" in out.result["note"]


def test_ion_image_stats(session):
    out = tools.run_tool(session, "ion_image_stats", {"mz": MZ_ALL})
    assert out.result["inside_acquired_range"] and out.result["coverage"] == 1.0
    out = tools.run_tool(session, "ion_image_stats", {"mz": 5000.0})
    assert out.result["inside_acquired_range"] is False


def test_segment_equals_direct_and_is_replayable(session):
    out = tools.run_tool(session, "segment", {"k": 2, "seed": 3})
    assert not out.error
    assert out.args["seed"] == 3 and out.args["method"] == "pca_kmeans"
    ref = segment(session.spectra, session.coordinates, k=2, seed=3,
                  shape=session.shape)
    stored = session.get(out.result["result_id"], "segmentation").obj
    np.testing.assert_array_equal(stored.labels, ref.labels)
    sizes = out.result["segmentation"]["segment_sizes"]
    assert sorted(sizes.values()) == [70, 70]          # 14 x 10 split in half
    # same call, same digest (replay property)
    again = tools.run_tool(session, "segment", out.args)
    assert again.digest == out.digest
    # markers: the left segment is marked by MZ_CORE, the right by MZ_RIM
    mz_by_seg = {}
    for m in out.result["markers"]:
        mz_by_seg.setdefault(m["segment"], []).append(m["mz"])
    flat = [m for v in mz_by_seg.values() for m in v]
    assert any(abs(m - MZ_CORE) < 1 for m in flat)
    assert any(abs(m - MZ_RIM) < 1 for m in flat)


def test_patterns_and_colocalization_chain(session):
    t = tools.run_tool(session, "targeted_extract",
                       {"mz_values": [MZ_CORE, MZ_RIM, MZ_ALL, 320.0, 450.0,
                                      520.0, 280.0, 350.0, 480.0, 530.0],
                        "tolerance": 5})
    s = tools.run_tool(session, "segment", {"k": 2})
    p = tools.run_tool(session, "spatial_patterns", {
        "targeted_id": t.result["result_id"],
        "segmentation_id": s.result["result_id"], "top_n": 10})
    assert not p.error, p.result
    cls = {round(r["mz"], 4): r["pattern"] for r in p.result["ions"]}
    assert cls[round(MZ_ALL, 4)].startswith("diffuse")
    assert "simulated data" in p.result["caveat"]
    assert "normalization" in p.result["patterns"]
    c = tools.run_tool(session, "colocalization", {
        "patterns_id": p.result["result_id"], "mz": MZ_CORE, "n": 3})
    # only three of the ten ions carry signal; the others are not correlated
    assert not c.error and len(c.result["partners"]) == 2
    r = {round(x["name"] and float(x["name"]), 4): x["r"]
         for x in c.result["partners"]}
    assert r[round(float(f"{MZ_RIM:.4f}"), 4)] < -0.9   # complementary halves
    assert abs(r[round(float(f"{MZ_ALL:.4f}"), 4)]) < 0.3
    bad = tools.run_tool(session, "colocalization", {
        "patterns_id": p.result["result_id"], "mz": 123.0})
    assert bad.error


def test_invalid_input_returns_error_objects(session):
    cases = [
        ("targeted_extract", {"mz_values": []}),
        ("targeted_extract", {"mz_values": [300.0], "tolerance": -1}),
        ("targeted_extract", {"mz_values": [300.0] * 201}),
        ("targeted_extract", {"mz_values": [300.0], "unit": "kDa"}),
        ("segment", {"k": 99}),
        ("segment", {"k": 2.5}),
        ("segment", {"nonsense": 1}),
        ("annotate_mz", {"mz": 300.0, "adduct": "M + Xx"}),
        ("describe_result", {"result_id": "nope:1"}),
        ("spatial_patterns", {"targeted_id": "targeted:99"}),
        ("no_such_tool", {}),
        ("ion_image_stats", {"mz": True}),
    ]
    for name, args in cases:
        out = tools.run_tool(session, name, args)
        assert out.error and "error" in out.result, (name, args)


def test_online_and_excerpt_tools_refused_by_default(session):
    out = tools.run_tool(session, "annotate_mz",
                         {"mz": 419.2792, "adduct": "M + H"})
    assert out.error and "switched off" in out.result["error"]
    t = tools.run_tool(session, "targeted_extract", {"mz_values": [MZ_ALL]})
    out = tools.run_tool(session, "ion_image_excerpt",
                         {"result_id": t.result["result_id"]})
    assert out.error and "switched off" in out.result["error"]


def test_excerpt_needs_approval_and_is_small(session):
    t = tools.run_tool(session, "targeted_extract", {"mz_values": [MZ_ALL]})
    rid = t.result["result_id"]
    session.allow_excerpts = True
    previews = []
    session.approve = lambda p: previews.append(p) or False
    out = tools.run_tool(session, "ion_image_excerpt", {"result_id": rid})
    assert out.error and "declined" in out.result["error"] and previews
    session.approve = lambda p: True
    out = tools.run_tool(session, "ion_image_excerpt",
                         {"result_id": rid, "size": 8})
    vals = np.array(out.result["values_0_to_1"])
    assert not out.error and vals.shape[0] <= 8 and vals.shape[1] <= 8
    assert vals.max() <= 1.0


def test_annotate_with_recorded_fixtures(ms):
    from msi_explorer._tests.conftest_online import recorded_fetch
    from msi_explorer.llm.session import AnalysisSession
    from msi_explorer import _online_db as db

    s = AnalysisSession(ms, fetch=recorded_fetch(), allow_online=True)
    out = tools.run_tool(s, "annotate_mz", {
        "mz": 419.2792, "adduct": "M + H", "sources": ["chebi"],
        "isotope_check": False})
    assert not out.error, out.result
    assert out.replayable is False
    assert out.result["candidates"][0]["formula"] == "C25H38O5"
    assert "putative" in out.result["evidence_statement"]
    e = out.result["candidates"][0]["entries"][0]
    assert e["source_version"] and e["retrieved"]
    assert "identified" not in str(out.result).lower()


def test_no_tool_text_claims_identification(session):
    import json
    blob = json.dumps(tools.tool_specs()).lower()
    for word in ("identified", "confirmed"):
        assert word not in blob


def test_top_peaks_finds_the_planted_ions_and_states_context(session):
    out = tools.run_tool(session, "top_peaks", {"n": 3})
    assert not out.error, out.result
    r = out.result
    assert {round(p["mz"], 4) for p in r["peaks"]} == {
        round(MZ_CORE, 4), round(MZ_RIM, 4), round(MZ_ALL, 4)}
    assert [p["rank"] for p in r["peaks"]] == [1, 2, 3]
    assert r["peaks"][0]["percent_of_base_peak"] == 100.0
    assert "mean intensity" in r["ranked_by"]
    assert r["normalization"] == session.ms.norm_type
    assert "putative" in r["caveat"] and "matrix" in r["caveat"]
    by = {round(p["mz"], 4): p for p in r["peaks"]}
    assert by[round(MZ_ALL, 4)]["coverage"] > 0.9       # everywhere
    assert 0.3 < by[round(MZ_CORE, 4)]["coverage"] < 0.7  # left half


def test_top_peaks_window_separation_and_errors(session):
    out = tools.run_tool(session, "top_peaks",
                         {"n": 5, "mz_min": MZ_RIM - 1, "mz_max": MZ_RIM + 1})
    mzs = [p["mz"] for p in out.result["peaks"]]
    assert abs(mzs[0] - MZ_RIM) < 1e-6
    assert all(MZ_RIM - 1 <= m <= MZ_RIM + 1 for m in mzs)
    ppm = [abs(a - b) / b * 1e6 for i, a in enumerate(mzs)
           for b in mzs[:i]]
    assert all(d >= 20 for d in ppm)
    assert tools.run_tool(session, "top_peaks", {"mz_min": 300}).error
    assert tools.run_tool(session, "top_peaks",
                          {"mz_min": 400, "mz_max": 300}).error
    assert tools.run_tool(session, "top_peaks", {"n": 500}).error
    # deterministic: same digest on repeat (replayable)
    a = tools.run_tool(session, "top_peaks", {"n": 4})
    b = tools.run_tool(session, "top_peaks", {"n": 4})
    assert a.digest == b.digest and a.replayable


def test_mass_error_tool_returns_statistics_only(session):
    from msi_explorer.llm.privacy import contains_array_like
    from msi_explorer.llm.tools import run_tool
    from .llm_fixtures import MZ_CORE

    out = run_tool(session, "mass_error", {"mz": MZ_CORE})
    assert not out.error
    assert not contains_array_like(out.result)
    assert out.result["n_used"] > 0 and "caveat" in out.result
    assert abs(out.result["median_ppm"]) < 1.0
    bad = run_tool(session, "mass_error", {"mz": 5000.0})
    assert bad.error


def test_interferences_tool_flags_close_pair(session):
    from msi_explorer.llm.tools import run_tool

    out = run_tool(session, "interferences",
                   {"mz_values": [217.0453, 217.0484, 300.0],
                    "resolving_power_200": 120000})
    assert not out.error
    assert out.result["n_flagged"] == 2
    ok = run_tool(session, "interferences", {"mz_values": [100.0, 300.0]})
    assert ok.result["n_flagged"] == 0
