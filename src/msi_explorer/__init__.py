try:
    from importlib.metadata import version as _version

    __version__ = _version("MSI-Explorer")
except Exception:  # not installed as a distribution (running from a checkout)
    __version__ = "2.0.0a1"

from ._maldi_ms_data import Maldi_MS
from ._database import DatabaseWindow
from ._reader import napari_get_reader
from ._widget import MSI_Explorer
from ._writer import write_metadata
from ._selection import SelectionWindow
from ._metadata import MetadataWindow

__all__ = (
    "Maldi_MS",
    "DatabaseWindow",
    "napari_get_reader",
    "write_metadata",
    "MSI_Explorer",
    "SelectionWindow",
    "MetadataWindow",
)
