"""Several datasets in one napari viewer (headless ViewerModel + offscreen Qt)."""
import numpy as np
import pytest

pytest.importorskip("napari")
from napari.components import ViewerModel  # noqa: E402
from qtpy.QtWidgets import QApplication, QMessageBox  # noqa: E402

from msi_explorer._widget import MSI_Explorer  # noqa: E402
from msi_explorer._maldi_ms_data import Maldi_MS  # noqa: E402

from .llm_fixtures import MZ_ALL, MZ_CORE, write_dataset  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def widget(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "exec",
                        lambda self: QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *a, **k: QMessageBox.StandardButton.Ok)
    viewer = ViewerModel()
    w = MSI_Explorer(viewer)
    a = write_dataset(tmp_path / "mouse_kidney_control_01.imzML", nx=14,
                      ny=10, seed=1)
    b = write_dataset(tmp_path / "mouse_kidney_treated_02.imzML", nx=18,
                      ny=9, seed=2)
    w._paths = (a, b)
    return w


def load(w, path):
    w._file_loaded(Maldi_MS(path), path)


def test_second_dataset_keeps_first_layers_tagged_and_hides_them(widget):
    w, viewer = widget, widget.viewer
    a, b = w._paths
    load(w, a)
    assert [l.name for l in viewer.layers if l.metadata.get("mz")]
    first = [l for l in viewer.layers if l.metadata.get("dataset")]
    assert first and all(l.metadata["dataset"] == "MKC01" for l in first)
    assert all(l.name.endswith(" @MKC01") for l in first)
    assert first[0].metadata["dataset_name"] == "mouse_kidney_control_01"
    load(w, b)
    assert w.registry.tags == ["MKC01", "MKT02"]
    assert w.registry.active_tag == "MKT02"
    assert all(not l.visible for l in first)           # hidden, not removed
    second = [l for l in viewer.layers
              if l.metadata.get("dataset") == "MKT02"]
    assert second and second[-1].visible
    assert w.selection_window.dataset_tag == "MKT02"
    assert w.selection_window.ms_object is w.registry.active.ms
    assert "MKT02" in w.label_dataset.text() and "2 loaded" in \
        w.label_dataset.text()
    # Reset keeps the title (regression: left-aligned title was lost)
    w.selection_window.reset_plot()
    assert w.selection_window.axes.get_title(loc="left").startswith("[MKT02]")
    # the plot title carries the tag once there are two datasets
    assert w.selection_window.axes.get_title(loc="left").startswith("[MKT02]")


def test_selecting_a_layer_of_the_other_dataset_activates_it(widget):
    w, viewer, sel = widget, widget.viewer, widget.selection_window
    a, b = w._paths
    load(w, a)
    load(w, b)
    layer_a = [l for l in viewer.layers
               if l.metadata.get("dataset") == "MKC01"][0]
    layer_a.visible = True
    viewer.layers.selection.select_only(layer_a)
    assert w.registry.active_tag == "MKC01"
    assert sel.ms_object is w.registry.get("MKC01").ms
    assert w.ms_object is sel.ms_object
    assert sel.axes.get_title(loc="left").startswith("[MKC01]")
    # markers/sync only use layers of the active dataset
    foreign = viewer.add_image(
        np.zeros((4, 4)), name="m/z 111.1 @MKT02",
        metadata={"mz": 111.1, "dataset": "MKT02"})
    own = layer_a.metadata["mz"]
    viewer.layers.selection.select_only(layer_a)
    viewer.layers.selection.add(foreign)
    viewer.layers.selection.active = layer_a
    assert w.registry.active_tag == "MKC01"
    assert sel._selected_mzs() == [own]
    assert not sel._in_active_dataset(foreign)


def test_display_image_is_tagged_per_dataset_and_scale_is_per_dataset(widget):
    w, viewer, sel = widget, widget.viewer, widget.selection_window
    a, b = w._paths
    load(w, a)
    f_a = sel.SCALE_FACTOR
    load(w, b)
    f_b = sel.SCALE_FACTOR
    assert f_a != f_b                         # 14x10 vs 18x9 pixels
    assert w.registry.get("MKC01").scale_factor == f_a
    assert w.registry.get("MKT02").scale_factor == f_b
    sel.display_image(MZ_ALL, 0.01)
    names = [l.name for l in viewer.layers]
    assert any(n.startswith("m/z") and n.endswith("@MKT02") for n in names)
    sel.radio_btn_replace_layer.setChecked(True)
    sel.display_image(MZ_CORE, 0.01)
    sel.display_image(MZ_ALL, 0.01)             # replaces, per dataset
    assert [l.name for l in viewer.layers].count("main view @MKT02") == 1
    w.set_active_dataset("MKC01")
    sel.display_image(MZ_CORE, 0.01)
    mains = [l.name for l in viewer.layers if l.name.startswith("main view")]
    assert sorted(mains) == ["main view @MKC01", "main view @MKT02"]


def test_switching_closes_windows_of_the_previous_dataset(widget):
    w, sel = widget, widget.selection_window
    a, b = w._paths
    load(w, a)
    sel.open_segmentation_window()
    assert sel.segmentation_window.isVisible()
    load(w, b)
    w.set_active_dataset("MKC01")
    assert not sel.segmentation_window.isVisible()
    sel.open_segmentation_window()
    assert "[MKC01]" in sel.segmentation_window.windowTitle()
    sel.segmentation_window.close()


def test_rename_updates_layers_and_rejects_bad_tags(widget):
    w, viewer = widget, widget.viewer
    a, b = w._paths
    load(w, a)
    load(w, b)
    w.rename_dataset("MKC01", "CTRL")
    names = [l.name for l in viewer.layers
             if l.metadata.get("dataset") == "CTRL"]
    assert names and all(n.endswith("@CTRL") for n in names)
    assert not any("MKC01" in l.name for l in viewer.layers)
    for bad in ("MKT02", "", "waytoolong"):
        with pytest.raises(ValueError):
            w.rename_dataset("CTRL", bad)
    assert sel_combo(w) == ["CTRL", "MKT02"]


def sel_combo(w):
    c = w.selection_window.combo_dataset
    return [c.itemText(i) for i in range(c.count())]


def test_same_file_is_not_loaded_twice_and_close_frees_layers(widget):
    w, viewer = widget, widget.viewer
    a, b = w._paths
    load(w, a)
    load(w, b)
    assert w.registry.find_path(a).tag == "MKC01"
    w.close_dataset("MKT02")
    assert w.registry.tags == ["MKC01"] and w.registry.active_tag == "MKC01"
    assert not [l for l in viewer.layers
                if l.metadata.get("dataset") == "MKT02"]
    w.close_dataset("MKC01")
    assert len(w.registry) == 0 and w.ms_object is None
    assert w.label_dataset.text() == "No dataset loaded"
    assert not [l for l in viewer.layers if l.metadata.get("dataset")]


def test_datasets_and_compare_windows(app, widget, tmp_path):
    from msi_explorer._compare_window import CompareWindow, parse_mzs
    from msi_explorer._datasets_window import DatasetsWindow
    w, viewer, sel = widget, widget.viewer, widget.selection_window
    a, b = w._paths
    load(w, a)
    load(w, b)
    dw = DatasetsWindow(sel)
    assert dw.table.rowCount() == 2 and dw.table.item(1, 6).text() == "●"
    dw.table.selectRow(0)
    dw.make_active()
    assert w.registry.active_tag == "MKC01"
    dw.close()

    assert parse_mzs("120.0556, 145.06;\n300  120.0556") == [
        120.0556, 145.06, 300.0]
    with pytest.raises(ValueError):
        parse_mzs("12x")
    cw = CompareWindow(sel)
    cw.mz_text.setPlainText(f"{MZ_ALL}\n{MZ_CORE}\n9999")
    cw.tol.setText("5")
    cw.run()
    import time
    t = time.time()
    while cw._worker is not None and time.time() - t < 60:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(10):
        app.processEvents()
    assert cw.result is not None and cw.table.rowCount() == 6
    cmp_layers = [l for l in viewer.layers if l.metadata.get("compare")]
    assert len(cmp_layers) == 4            # 2 ions inside x 2 datasets
    assert {l.name for l in cmp_layers} == {
        f"m/z {MZ_ALL:.4f} @MKC01", f"m/z {MZ_ALL:.4f} @MKT02",
        f"m/z {MZ_CORE:.4f} @MKC01", f"m/z {MZ_CORE:.4f} @MKT02"}
    # same contrast limits for both datasets of one ion
    lim = {l.name: tuple(l.contrast_limits) for l in cmp_layers}
    assert lim[f"m/z {MZ_ALL:.4f} @MKC01"] == lim[f"m/z {MZ_ALL:.4f} @MKT02"]
    assert viewer.grid.enabled and tuple(viewer.grid.shape) == (3, 2)
    assert cw.warnings.isVisible() or not cw.warnings.isHidden()
    # table has the 'no data' row for the out-of-range ion
    cells = [cw.table.item(r, 7).text() for r in range(6)]
    assert cells.count("no") == 2
    # layers of the comparison belong to their dataset (selection follows)
    viewer.layers.selection.select_only(cmp_layers[0])
    assert w.registry.active_tag == cmp_layers[0].metadata["dataset"]
    out = tmp_path / "cmp.csv"
    from qtpy.QtWidgets import QFileDialog
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(out), ""))
    cw.save_table()
    text = out.read_text()
    assert text.splitlines()[0].startswith('m/z,dataset')
    assert "normalization" in (tmp_path / "cmp_settings.txt").read_text()
    cw.remove_layers()
    assert not [l for l in viewer.layers if l.metadata.get("compare")]


def test_targeted_table_flags_interference_and_mass_error_window(widget):
    from msi_explorer._targeted_window import TargetedWindow
    from msi_explorer._mass_error_window import MassErrorWindow

    w, viewer, sel = widget, widget.viewer, widget.selection_window
    load(w, w._paths[0])
    keys = [f"{MZ_CORE:.4f}", f"{MZ_ALL:.4f}", f"{MZ_ALL * (1 + 6e-6):.4f}"]
    sel.modified_metabolites = {
        keys[0]: [("core", "C6H12O6")],
        keys[1]: [("all-a", "C3H6O3"), ("all-b", "C3H6O3")],   # isomers
        keys[2]: [("near", "C4H8O3")],                          # isobar
    }
    sel.combobox_adduct.addItem("[M-H]-")
    tw = TargetedWindow(sel)
    tw.tol.setText("5")
    tw.unit.setCurrentText("ppm")
    tw.rp.setText("120000")
    tw.targets = keys
    assert tw._interference().get(keys[1])        # isomer at the same key
    assert keys[0] not in tw._interference()
    tw.n_pixels = sel.ms_object.num_spectra
    tw.n_outside, tw.range_text = 0, "?"
    imgs = np.ones((3, 10, 14))
    tw._done(imgs)
    by = {r["m/z"]: r for r in tw.rows}
    assert "isomer" in by[float(keys[1])]["interference"]
    assert "interference" in tw.rows[0]
    assert tw.btn_error.isEnabled()
    me = MassErrorWindow(sel, [MZ_CORE], ["core"], 0)
    me.compute()
    for _ in range(300):
        QApplication.processEvents()
        if me.btn.isEnabled() and "Computing" not in me.status.text():
            break
        import time
        time.sleep(0.05)
    assert "Median" in me.status.text() or "Only" in me.status.text()
    assert any(l.metadata.get("kind") == "mass_error_ppm"
               for l in viewer.layers)
