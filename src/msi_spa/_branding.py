"""Window title and icon of the napari main window."""
import os

from ._style import LOGO_PATH_PARTS, WINDOW_TITLE


def apply_branding(viewer) -> None:
    """Set the napari window title and icon (best effort, never raises)."""
    try:
        viewer.title = WINDOW_TITLE
    except Exception:
        pass
    try:
        from qtpy.QtGui import QIcon

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            *LOGO_PATH_PARTS)
        window = viewer.window._qt_window
        window.setWindowIcon(QIcon(path))
        window.setWindowTitle(WINDOW_TITLE)
    except Exception:
        pass
