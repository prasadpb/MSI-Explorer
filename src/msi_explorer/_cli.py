"""Command-line entry point: ``msi-explorer`` (start) and ``--check``.

``run_checks`` is GUI-free so it can be tested headless; it reports problems
before the first dataset is opened (versions, Qt binding, bundled example).
"""
import argparse
import os
import platform
import sys

EXAMPLE = os.path.join(os.path.dirname(__file__), "_tests", "data",
                       "Example_Processed.imzML")


def version():
    try:
        from importlib.metadata import version as _v
        return _v("MSI-Explorer")
    except Exception:  # not installed as a distribution
        return "unknown"


def _ver(module):
    try:
        mod = __import__(module)
        return True, getattr(mod, "__version__", "installed")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_checks(example=EXAMPLE):
    """Return ``[(name, ok, detail), ...]``; never raises."""
    rows = [("python", sys.version_info >= (3, 8),
             f"{platform.python_version()} on {platform.system()}"),
            ("MSI-Explorer", True, version())]
    for mod in ("numpy", "scipy", "sklearn", "cv2", "numba", "pyimzml",
                "matplotlib", "qtpy", "napari"):
        ok, detail = _ver(mod)
        rows.append((mod, ok, detail))
    try:
        import qtpy
        rows.append(("Qt binding", True,
                     f"{qtpy.API_NAME} {qtpy.QT_VERSION}"))
    except Exception as exc:
        rows.append(("Qt binding", False, str(exc)))
    try:
        from msi_explorer._maldi_ms_data import Maldi_MS
        ms = Maldi_MS(example)
        n = ms.get_num_spectra()
        rows.append(("bundled example", n > 0, f"{n} spectra loaded"))
    except Exception as exc:
        rows.append(("bundled example", False,
                     f"{type(exc).__name__}: {exc}"))
    for mod in ("_segmentation", "_patterns", "_registration", "_annotate"):
        try:
            __import__(f"msi_explorer.{mod}")
            rows.append((f"analysis module {mod[1:]}", True, "imports"))
        except Exception as exc:
            rows.append((f"analysis module {mod[1:]}", False, str(exc)))
    return rows


def print_checks(rows, out=print):
    for name, ok, detail in rows:
        out(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    bad = [r for r in rows if not r[1]]
    out("All checks passed." if not bad else
        f"{len(bad)} check(s) failed - see docs/TROUBLESHOOTING.md")
    return not bad


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="msi-explorer",
        description="Start napari with MSI-Explorer docked.")
    p.add_argument("--check", action="store_true",
                   help="print an installation self-check and exit")
    p.add_argument("--version", action="store_true")
    a = p.parse_args(argv)
    if a.version:
        print(version())
        return 0
    if a.check:
        return 0 if print_checks(run_checks()) else 1
    import napari
    viewer = napari.Viewer()
    viewer.window.add_plugin_dock_widget("MSI-Explorer", "MSI-Explorer")
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
