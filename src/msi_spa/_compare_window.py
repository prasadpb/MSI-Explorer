"""Compare the same ions across several loaded datasets.

Adds one image layer per ion and dataset (name ``m/z 119.9560 @TAG``), with
the same contrast limits per ion if wished, optionally arranged in napari's
grid (rows = ions, columns = datasets), plus a statistics table. Datasets
are not aligned, resampled or merged; nothing is normalized here.
"""
import math
import re

from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ._compare import CompareInput, compare_ions, rows_to_csv_text
from ._style import STYLE
from ._datasets import layer_name
from ._plot_utils import layer_mz

SHOWN = ["m/z", "dataset", "total_intensity", "mean_intensity",
         "max_intensity", "coverage", "mass_offset_ppm", "in_range"]
MAX_IONS = 40


def parse_mzs(text):
    """m/z values from free text (spaces, commas, semicolons, new lines;
    decimal commas are not accepted to avoid ambiguity)."""
    out = []
    for tok in re.split(r"[\s,;]+", text.strip()):
        if not tok:
            continue
        try:
            v = float(tok)
        except ValueError:
            raise ValueError(f"'{tok}' is not a number")
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"invalid m/z {tok}")
        out.append(v)
    seen, uniq = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


@thread_worker(ignore_errors=True)
def _run(inputs, mzs, tol, unit, offsets):
    return compare_ions(inputs, mzs, tol=tol, unit=unit, offsets=offsets)


class CompareWindow(QWidget):
    """
    Parameters
    ----------
    selection : SelectionWindow
        owner; provides the registry (``selection.registry``) and viewer
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.viewer = selection.viewer
        self.result = None
        self._worker = None
        self.setObjectName("msi_window")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("Compare datasets – napari-MSI Spatial Explorer")
        self.resize(900, 760)
        self.setLayout(QVBoxLayout())

        self.layout().addWidget(self._label(
            "Datasets to compare (at least two). Intensities of different "
            "datasets are comparable only if they were processed and "
            "normalized in the same way; the result says how each was "
            "processed.", wrap=True))
        self.list = QListWidget()
        self.list.setMaximumHeight(110)
        for ds in selection.registry:
            item = QListWidgetItem(f"{ds.tag}  –  {ds.name}  "
                                   f"[{ds.processing()}]")
            item.setData(Qt.ItemDataRole.UserRole, ds.tag)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(ds.path)
            self.list.addItem(item)
        self.layout().addWidget(self.list)

        self.layout().addWidget(self._label("m/z values (one per line or "
                                            "separated by space, comma or "
                                            "semicolon):"))
        self.mz_text = QPlainTextEdit()
        self.mz_text.setPlaceholderText("e.g. 120.0556\n145.0613\n"
                                        "885.5499")
        self.mz_text.setMaximumHeight(90)
        self.layout().addWidget(self.mz_text)

        row = QHBoxLayout()
        self.btn_from_layers = QPushButton("From selected layers")
        self.btn_from_layers.setToolTip(
            "Take the m/z of the ion-image layers selected in napari")
        self.btn_from_layers.clicked.connect(self.mz_from_layers)
        row.addWidget(self.btn_from_layers)
        row.addWidget(QLabel("Tolerance ±"))
        self.tol = QLineEdit("5")
        self.tol.setMaximumWidth(70)
        row.addWidget(self.tol)
        self.unit = QComboBox()
        self.unit.addItems(["ppm", "Da"])
        self.unit.setToolTip("ppm for high-resolution data; Da only for "
                             "low-resolution data")
        row.addWidget(self.unit)
        row.addStretch(1)
        self.layout().addLayout(row)

        self.chk_shared = QCheckBox("Same contrast limits for all datasets "
                                    "(per ion)")
        self.chk_shared.setChecked(True)
        self.chk_grid = QCheckBox("Arrange in napari grid (rows = ions, "
                                  "columns = datasets)")
        self.chk_grid.setChecked(True)
        self.chk_offsets = QCheckBox("Mass offset check (reads all spectra "
                                     "once per dataset)")
        self.chk_offsets.setChecked(True)
        for c in (self.chk_shared, self.chk_grid, self.chk_offsets):
            self.layout().addWidget(c)

        row = QHBoxLayout()
        self.btn_run = QPushButton("Compare")
        self.btn_run.setProperty("accent", True)
        self.btn_save = QPushButton("Save table (CSV)")
        self.btn_save.setEnabled(False)
        self.btn_clear = QPushButton("Remove comparison layers")
        for b in (self.btn_run, self.btn_save, self.btn_clear):
            row.addWidget(b)
        row.addStretch(1)
        self.layout().addLayout(row)
        self.btn_run.clicked.connect(self.run)
        self.btn_save.clicked.connect(self.save_table)
        self.btn_clear.clicked.connect(self.remove_layers)

        self.status = QLabel("")
        self.layout().addWidget(self.status)
        self.warnings = QTextBrowser()
        self.warnings.setMaximumHeight(110)
        self.warnings.hide()
        self.layout().addWidget(self.warnings)
        self.table = QTableWidget(0, len(SHOWN))
        self.table.setHorizontalHeaderLabels(
            [c.replace("_", " ") for c in SHOWN])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.layout().addWidget(self.table, 1)

    @staticmethod
    def _label(text, wrap=False):
        lab = QLabel(text)
        lab.setWordWrap(wrap)
        return lab

    # ------------------------------------------------------------------
    def chosen_tags(self):
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def mz_from_layers(self):
        mzs = []
        step = 0
        for layer in self.viewer.layers.selection:
            mz = layer_mz(getattr(layer, "metadata", None), step)
            if mz is not None and round(mz, 4) not in mzs:
                mzs.append(round(mz, 4))
        if not mzs:
            QMessageBox.information(self, "No ion layers",
                                    "Select ion-image layers in napari "
                                    "first.")
            return
        self.mz_text.setPlainText("\n".join(f"{m:.4f}" for m in mzs))

    def _inputs(self, tags):
        out = []
        for tag in tags:
            ds = self.selection.registry.get(tag)
            ms = ds.ms
            out.append(CompareInput(
                tag, ds.name, ms.get_all_spectra(), ms.coordinates, ds.shape,
                ms.norm_type, ds.processing()))
        return out

    def run(self):
        if self._worker is not None:
            return
        tags = self.chosen_tags()
        if len(tags) < 2:
            self.status.setText("Tick at least two datasets.")
            return
        try:
            mzs = parse_mzs(self.mz_text.toPlainText())
            tol = float(self.tol.text().replace(",", "."))
        except ValueError as exc:
            self.status.setText(f"Input error: {exc}")
            return
        if not mzs:
            self.status.setText("Enter at least one m/z.")
            return
        if len(mzs) > MAX_IONS:
            self.status.setText(f"At most {MAX_IONS} m/z values (one layer "
                                "per ion and dataset).")
            return
        if tol <= 0:
            self.status.setText("The tolerance must be positive.")
            return
        self.btn_run.setEnabled(False)
        self.status.setText("Comparing ...")
        worker = _run(self._inputs(tags), mzs, tol, self.unit.currentText(),
                      self.chk_offsets.isChecked())
        worker.returned.connect(self._done)
        worker.errored.connect(self._failed)
        self._worker = worker
        worker.start()

    def _failed(self, exc):
        self._worker = None
        self.btn_run.setEnabled(True)
        self.status.setText(f"Failed: {exc}")

    def _done(self, result):
        self._worker = None
        self.btn_run.setEnabled(True)
        self.result = result
        self._fill_table(result)
        self._show_warnings(result)
        self._add_layers(result)
        self.btn_save.setEnabled(True)
        self.status.setText(
            f"{len(result.mzs)} ion(s) × {len(result.tags)} datasets. "
            "Layers are named 'm/z … @TAG'.")

    # ------------------------------------------------------------------
    def _fill_table(self, result):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(result.rows))
        for r, row in enumerate(result.rows):
            for c, key in enumerate(SHOWN):
                v = row[key]
                if v is None:
                    text = "n/a" if key != "in_range" else "no"
                elif isinstance(v, bool):
                    text = "yes" if v else "no"
                elif key == "m/z":
                    text = f"{v:.4f}"
                elif isinstance(v, float):
                    text = f"{v:.4g}"
                else:
                    text = str(v)
                item = QTableWidgetItem(text)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    item.setData(Qt.ItemDataRole.UserRole, float(v))
                item.setToolTip(f"normalization: {row['normalization']}\n"
                                f"processing: {row['processing']}")
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _show_warnings(self, result):
        if not result.warnings:
            self.warnings.hide()
            return
        self.warnings.setHtml("<br>".join(
            "<span style='color:#b45f06'>&#9888; " + w.replace("<", "&lt;")
            + "</span>" for w in result.warnings))
        self.warnings.show()

    def remove_layers(self):
        for layer in [l for l in self.viewer.layers
                      if (getattr(l, "metadata", None) or {}).get("compare")]:
            self.viewer.layers.remove(layer)

    def _add_layers(self, result):
        self.remove_layers()
        reg = self.selection.registry
        n_ions, n_ds = len(result.mzs), len(result.tags)
        added = []
        for j, mz in enumerate(result.mzs):
            for tag in result.tags:
                if not result.inside[tag][j]:
                    continue                     # no data: no layer
                ds = reg.get(tag)
                img = result.images[tag][j]
                f = ds.scale_factor or max(
                    int(math.sqrt(5000000 / img.size)), 1)
                if ds.scale_factor is None:
                    ds.scale_factor = f
                kw = {}
                if self.chk_shared.isChecked():
                    kw["contrast_limits"] = (0.0, float(result.limits[j]))
                layer = self.viewer.add_image(
                    img, name=layer_name(f"m/z {mz:.4f}", tag),
                    colormap="inferno", scale=(f, f),
                    translate=((f - 1) / 2.0,) * 2,
                    metadata={"mz": mz, "dataset": tag,
                              "dataset_name": ds.name, "compare": True},
                    **kw)
                added.append((j, tag, layer))
        if self.chk_grid.isChecked() and added:
            self._arrange_grid(added, n_ions, n_ds, result.tags)

    def _arrange_grid(self, added, n_ions, n_ds, tags):
        grid = self.viewer.grid
        grid.enabled = True
        grid.shape = (n_ions, n_ds)
        # napari places layers cell by cell; check where it put ours when
        # the version can tell, and flip the order if needed
        pos = getattr(grid, "position", None)
        if pos is None:
            return
        try:
            layers = list(self.viewer.layers)
            first = layers.index(added[0][2])
            r, c = pos(first, layers)
            if (r, c) != (added[0][0], tags.index(added[0][1])):
                for _, _, layer in added:
                    self.viewer.layers.move(self.viewer.layers.index(layer),
                                            0)
        except Exception:                       # layout is cosmetic only
            pass

    def save_table(self):
        if not self.result:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save comparison table", "dataset_comparison.csv",
            "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(rows_to_csv_text(self.result.rows))
            f.write("\n")
        meta = self.result.meta
        with open(path[:-4] + "_settings.txt" if path.endswith(".csv")
                  else path + "_settings.txt", "w", encoding="utf-8") as f:
            f.write(f"tolerance: {meta['tolerance']} {meta['unit']}\n")
            f.write(f"contrast limits: {meta['limits_rule']}\n")
            for tag, d in meta["datasets"].items():
                f.write(f"{tag}: {d['name']}; normalization "
                        f"{d['normalization']}; processing "
                        f"{d['processing']}; {d['pixels']} pixels\n")
            for w in self.result.warnings:
                f.write("WARNING: " + w + "\n")
