"""tools/benchmark_anatomy.py on simulated data with a known geometry."""
import importlib.util
import json
import os

import matplotlib.image as mpimg
import numpy as np

from .llm_fixtures import write_dataset

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools",
                    "benchmark_anatomy.py")


def _load():
    spec = importlib.util.spec_from_file_location("benchmark_anatomy", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ellipse(shape, cy, cx, ry, rx, rot=0.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    y, x = yy - cy, xx - cx
    c, s = np.cos(rot), np.sin(rot)
    return ((c * x + s * y) / rx) ** 2 + ((-s * x + c * y) / ry) ** 2 <= 1


def test_registration_recovers_scale_and_rotation():
    mod = _load()
    msi = _ellipse((60, 40), 30, 20, 25, 15)
    # HE: same shape, 3x larger, rotated by 5 degrees, shifted
    he = _ellipse((200, 150), 105, 70, 75, 45, np.deg2rad(5))
    reg = mod.register(he, msi)
    assert reg["dice"] > 0.95
    assert 2.7 < reg["scale_he_px_per_msi_px"] < 3.3
    assert reg["dice_if_shifted_3px"] < reg["dice"]


def test_regions_scoring_and_outputs(tmp_path):
    mod = _load()
    nx, ny = 40, 24
    f = write_dataset(tmp_path / "d.imzML", nx=nx, ny=ny)
    he = np.ones((96, 160, 3))
    he[8:88, 10:150] = (0.8, 0.3, 0.7)           # pink tissue on white
    roi = np.ones((ny, nx), float)
    mpimg.imsave(tmp_path / "roi.png", roi, cmap="gray", vmin=0, vmax=1)
    mpimg.imsave(tmp_path / "he.png", he)
    up = 4
    reg = np.full((ny * up, nx * up, 3), 255, np.uint8)
    reg[:, : nx * up // 2] = (255, 0, 0)         # left half = cortex
    reg[:, nx * up // 2:] = (0, 255, 0)          # right half = medulla
    mpimg.imsave(tmp_path / "regions.png", reg)
    rep, base = mod.run(str(tmp_path / "he.png"), f, str(tmp_path / "out"),
                        roi_mask=str(tmp_path / "roi.png"),
                        regions=str(tmp_path / "regions.png"), k=2,
                        log=lambda *_: 0)
    assert os.path.exists(base + "_registration.png")
    assert os.path.exists(base + "_template.png")
    assert os.path.exists(base + "_template_with_outline.png")
    s = rep["segmentation"]
    assert s["ari"] > 0.9 and s["nmi"] > 0.9
    assert json.load(open(base + ".json"))["registration"]["dice"] > 0
    md = open(base + ".md", encoding="utf-8").read()
    assert "serial section" in md and "ARI" in md


def test_regions_image_must_match_grid(tmp_path):
    mod = _load()
    mpimg.imsave(tmp_path / "r.png", np.zeros((50, 70, 3)))
    try:
        mod.read_regions(str(tmp_path / "r.png"), (24, 40))
    except ValueError as e:
        assert "multiple" in str(e)
    else:
        raise AssertionError("expected ValueError")
