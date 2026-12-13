"""List of the loaded datasets: tags, size, processing; rename and close."""
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ._style import STYLE

HEADERS = ["Tag", "Name", "Spectra", "Image (x × y)", "In memory (MB)",
           "Processing", "Active"]


class DatasetsWindow(QWidget):
    """
    Parameters
    ----------
    selection : SelectionWindow
        owner; its ``parent`` (the main widget) holds the registry and
        performs activation, renaming and closing
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.main = selection.parent
        self.setObjectName("msi_window")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("Datasets – napari-MSI Spatial Explorer")
        self.resize(820, 320)
        self.setLayout(QVBoxLayout())
        self.layout().addWidget(QLabel(
            "Every loaded dataset stays in memory and keeps its image "
            "layers (layer names end with @TAG; the full name is in the "
            "layer metadata). The active dataset is the one the spectrum "
            "window, analyses and chat agent use."))
        self.layout().itemAt(0).widget().setWordWrap(True)
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.layout().addWidget(self.table, 1)
        self.memory = QLabel("")
        self.layout().addWidget(self.memory)
        row = QHBoxLayout()
        self.btn_active = QPushButton("Make active")
        self.btn_rename = QPushButton("Rename tag…")
        self.btn_close = QPushButton("Close dataset")
        self.btn_close.setToolTip("Removes its image layers and frees its "
                                  "memory")
        for b in (self.btn_active, self.btn_rename, self.btn_close):
            row.addWidget(b)
        row.addStretch(1)
        self.layout().addLayout(row)
        self.btn_active.clicked.connect(self.make_active)
        self.btn_rename.clicked.connect(self.rename)
        self.btn_close.clicked.connect(self.close_selected)
        self.table.itemDoubleClicked.connect(lambda *_: self.make_active())
        self.refresh()

    # ------------------------------------------------------------------
    @property
    def registry(self):
        return self.main.registry

    def _selected_tag(self):
        r = self.table.currentRow()
        if r < 0:
            return None
        return self.table.item(r, 0).text()

    def refresh(self):
        reg = self.registry
        self.table.setRowCount(len(reg))
        for r, ds in enumerate(reg):
            ny, nx = ds.shape
            cells = [ds.tag, ds.name, f"{ds.n_spectra}", f"{nx} × {ny}",
                     f"{ds.nbytes / 2 ** 20:.0f}", ds.processing(),
                     "●" if ds.tag == reg.active_tag else ""]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(f"{ds.name}\n{ds.path}")
                if c in (2, 4, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        text = f"{len(reg)} dataset(s) in memory, " \
               f"{reg.total_bytes / 2 ** 20:.0f} MB of spectra."
        try:
            import psutil
            avail = psutil.virtual_memory().available / 2 ** 20
            text += f" {avail:.0f} MB of RAM available."
        except ImportError:
            pass
        self.memory.setText(text)

    def make_active(self):
        tag = self._selected_tag()
        if tag:
            self.main.set_active_dataset(tag)
            self.refresh()

    def rename(self):
        tag = self._selected_tag()
        if not tag:
            return
        new, ok = QInputDialog.getText(
            self, "Rename tag", f"New tag for '{tag}' (max 6 characters, "
            "letters, digits, _ or -):", text=tag)
        if not ok:
            return
        try:
            self.main.rename_dataset(tag, new)
        except ValueError as exc:
            QMessageBox.warning(self, "Tag not changed", str(exc))
        self.refresh()

    def close_selected(self):
        tag = self._selected_tag()
        if not tag:
            return
        r = QMessageBox.question(
            self, "Close dataset",
            f"Close '{tag}'? Its image layers are removed and its memory "
            "is freed. The file is not changed.")
        if r == QMessageBox.StandardButton.Yes:
            self.main.close_dataset(tag)
            self.refresh()
