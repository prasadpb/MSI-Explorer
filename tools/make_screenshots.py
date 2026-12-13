"""Render the documentation screenshots from the bundled example dataset.

Usage (headless is fine)::

    QT_QPA_PLATFORM=offscreen python tools/make_screenshots.py [out_dir]

Only the bundled example in ``src/msi_spa/_tests/data`` is used, so the images
contain no user data. Re-run after GUI changes to keep the docs current.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "msi_spa" / "_tests" / "data" / "Example_Processed.imzML"


def _grab(widget, path: Path) -> None:
    from qtpy.QtWidgets import QApplication

    widget.show()
    for _ in range(5):
        QApplication.processEvents()
    widget.grab().save(str(path))
    print("wrote", path)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    gl = "--gl" in argv
    argv = [a for a in argv if a != "--gl"]
    out = Path(argv[0]) if argv else ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)

    import napari
    from qtpy.QtWidgets import QApplication, QMessageBox

    # never block on modal dialogs when running unattended
    QMessageBox.exec = lambda self: QMessageBox.StandardButton.No

    from msi_spa import MSI_Spa, napari_get_reader

    # The napari canvas needs OpenGL, which headless machines lack, so the
    # plug-in's own windows are captured; the viewer itself stays hidden.
    try:  # (skipped on machines with OpenGL) no OpenGL on headless machines: let napari create image layers
        if gl:
            raise ImportError
        import napari._vispy.layers.image as _vimg

        _vimg.get_gl_extensions = lambda: "texture_float"
    except Exception:
        pass
    viewer = napari.Viewer(show=gl)
    widget = MSI_Spa(viewer)
    _grab(widget, out / "01_plugin_start.png")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = napari_get_reader(str(DATA))(str(DATA))
    widget._file_loaded(ms, str(DATA))
    for _ in range(10):
        QApplication.processEvents()
    _grab(widget, out / "02_main_panel_loaded.png")
    _grab(widget.selection_window, out / "02b_spectrum_window.png")

    sel = widget.selection_window
    for name, fn in (
        ("03_targeted", "open_targeted_window"),
        ("04_segmentation", "open_segmentation_window"),
        ("05_spatial_patterns", "open_patterns_window"),
        ("06_online_search", "open_online_window"),
        ("07_registration", "open_registration_window"),
        ("08_chat_agent", "open_chat_window"),
    ):
        try:
            getattr(sel, fn)()
            for _ in range(5):
                QApplication.processEvents()
            win = [w for w in QApplication.topLevelWidgets()
                   if w.isVisible() and w is not widget and w is not sel][-1]
            _grab(win, out / f"{name}.png")
            win.close()
        except Exception as exc:  # keep going; report what failed
            print("skipped", name, type(exc).__name__, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
