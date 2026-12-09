"""Headless tests for the spectrum plot helpers."""
import numpy as np
import pytest

from msi_explorer._plot_utils import (
    ppm_to_da,
    spectrum_type_from_metadata,
    visible_ymax,
    zoom_limits,
)

BOUNDS = (100.0, 200.0)


def test_zoom_in_keeps_cursor_position_fixed():
    low, high = zoom_limits((100.0, 200.0), 150.0, 0.5, BOUNDS)
    assert (low, high) == (125.0, 175.0)
    # cursor at 3/4 of the axis stays at 3/4 after zooming
    low, high = zoom_limits((100.0, 200.0), 175.0, 0.5, BOUNDS)
    assert (175.0 - low) / (high - low) == pytest.approx(0.75)


def test_zoom_out_is_clamped_to_data_range():
    assert zoom_limits((140.0, 160.0), 150.0, 100.0, BOUNDS) == BOUNDS


def test_zoom_near_edge_shifts_window_inside():
    low, high = zoom_limits((100.0, 140.0), 100.0, 1.5, BOUNDS)
    assert low == 100.0
    assert high == pytest.approx(160.0)  # width 60, not shrunk


def test_ppm_to_da():
    assert ppm_to_da(1000.0, 5.0) == pytest.approx(0.005)
    assert ppm_to_da(140.0673, 0.0) == 0.0


def test_visible_ymax():
    mz = np.array([1.0, 2.0, 3.0, 4.0])
    inten = np.array([5.0, 9.0, 2.0, 7.0])
    assert visible_ymax(mz, inten, (2.5, 4.5)) == 7.0
    assert visible_ymax(mz, inten, (10.0, 11.0)) == 0.0


def test_spectrum_type_from_metadata():
    assert spectrum_type_from_metadata({"a": "profile spectrum"}) == "profile"
    assert spectrum_type_from_metadata({"a": "MS:1000127"}) == "centroid"
    assert spectrum_type_from_metadata({"a": "x"}) is None
    both = {"a": "profile spectrum", "b": "centroid spectrum"}
    assert spectrum_type_from_metadata(both) is None


def test_example_file_declares_profile():
    from msi_explorer import napari_get_reader

    f = "src/msi_explorer/_tests/data/Example_Processed.imzML"
    ms = napari_get_reader(f)(f)
    assert ms.declared_type == "profile"
    assert ms.check_centroid() is False


def test_y_limits_start_at_zero_with_headroom():
    from msi_explorer._plot_utils import y_limits

    assert y_limits([0.0, 10.0, 4.0]) == (0.0, pytest.approx(10.5))


def test_y_limits_keep_negative_values_and_handle_empty():
    from msi_explorer._plot_utils import y_limits

    low, high = y_limits([-3.0, 5.0])
    assert low == -3.0 and high == pytest.approx(5.25)
    assert y_limits([]) == (0.0, 1.0)
    assert y_limits([0.0, 0.0]) == (0.0, 1.0)


def test_layer_mz_single_stack_and_missing():
    from msi_explorer._plot_utils import layer_mz

    assert layer_mz({"mz": 140.0673}) == 140.0673
    assert layer_mz({"mz_list": [100.0, 200.0, 300.0]}, step=1) == 200.0
    assert layer_mz({"mz_list": [100.0]}, step=5) is None
    assert layer_mz({}) is None and layer_mz(None) is None
    assert layer_mz({"other": 1}) is None


def test_zoom_window_centred_clamped_and_wide():
    from msi_explorer._plot_utils import zoom_window

    assert zoom_window(150.0, 5.0, (100.0, 200.0)) == (147.5, 152.5)
    assert zoom_window(101.0, 5.0, (100.0, 200.0)) == (100.0, 105.0)
    assert zoom_window(199.0, 5.0, (100.0, 200.0)) == (195.0, 200.0)
    assert zoom_window(150.0, 5.0, (149.0, 151.0)) == (149.0, 151.0)
