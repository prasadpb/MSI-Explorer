"""Window for spatial pattern classification and co-localization."""
import csv
import json
import math
import re

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import _patterns as pt
from ._datasets import layer_dataset, layer_name

COLUMNS = [
    ("Ion", "name"), ("m/z", "mz"), ("Pattern", "pattern"),
    ("Margin", "margin"), ("Group", "group"), ("Segment", "best_segment"),
    ("Coverage", "coverage"), ("Moran I", "moran_i"),
    ("Plane R2", "plane_r2"), ("Edge corr", "edge_corr"),
    ("Hot share", "hot_share"),
]
HELP = (
    "Patterns are descriptive classes from fixed thresholds on image "
    "descriptors (not biological conclusions); borderline calls have a "
    "small margin. Correlations have no p-values (neighbouring pixels are "
    "not independent); compare with the trend-corrected value."
)
PREFIX = re.compile(r"^\[[^\]]*\]\s*")


class NumItem(QTableWidgetItem):
    """Table item that sorts numerically."""

    def __lt__(self, other):
        a, b = self.data(Qt.ItemDataRole.UserRole + 1), \
            other.data(Qt.ItemDataRole.UserRole + 1)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        return super().__lt__(other)


@thread_worker
def _run(images, names, mzs, mask, labels, thresholds, params):
    return pt.analyze(images, names, mzs, mask, labels=labels,
                      thresholds=thresholds, **params)


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if not np.isfinite(value) else f"{value:.3g}"
    return str(value)


class PatternsWindow(QWidget):
    """
    Classify the spatial pattern of ion images and group co-localizing ions.

    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ms_object, viewer, SCALE_FACTOR, last_targeted
        (stack from the targeted window) and last_segmentation
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.result = None
        self.sources = []
        self.setWindowTitle("Spatial patterns")
        self.resize(900, 700)
        self.setLayout(QVBoxLayout())
        ms = selection.ms_object
        self.shape = (int(max(c[1] for c in ms.coordinates)),
                      int(max(c[0] for c in ms.coordinates)))
        targeted = getattr(selection, "last_targeted", None)
        segmentation = getattr(selection, "last_segmentation", None)

        self.use_targeted = QCheckBox(
            f"Targeted ion images ({len(targeted['rows'])})" if targeted
            else "Targeted ion images (none extracted yet)")
        self.use_targeted.setEnabled(bool(targeted))
        self.use_targeted.setChecked(bool(targeted))
        self.use_layers = QCheckBox("Selected ion-image layers in napari")
        self.use_layers.setChecked(not targeted)
        self.layout().addWidget(self.use_targeted)
        self.layout().addWidget(self.use_layers)

        form = QFormLayout()
        self.mask_mode = QComboBox()
        self.mask_mode.addItem("Acquired pixels", "acquired")
        self.mask_mode.addItem("Pixels inside segments (needs segmentation)",
                               "segments")
        self.mask_mode.model().item(1).setEnabled(segmentation is not None)
        self.group_method = QComboBox()
        self.group_method.addItem("Correlation (hierarchical)", "correlation")
        self.group_method.addItem("Descriptors (k-means)", "descriptor")
        self.k = QSpinBox()
        self.k.setRange(0, 20)
        self.k.setSpecialValueText("auto (silhouette)")
        self.corr = QComboBox()
        self.corr.addItem("Pearson (joint zeros excluded)", "pearson")
        self.corr.addItem("Spearman (ranks over mask)", "spearman")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        form.addRow("Mask", self.mask_mode)
        form.addRow("Group ions by", self.group_method)
        form.addRow("Groups (k)", self.k)
        form.addRow("Co-localization", self.corr)
        form.addRow("Random seed", self.seed)
        self.layout().addLayout(form)

        self.thr_box = QGroupBox("Edit thresholds")
        self.thr_box.setCheckable(True)
        self.thr_box.setChecked(False)
        thr_form = QFormLayout(self.thr_box)
        self.thr = {}
        for key, value in pt.DEFAULT_THRESHOLDS.items():
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0, 1e6)
            spin.setValue(value)
            self.thr[key] = spin
            thr_form.addRow(key, spin)
        self.thr_box.toggled.connect(
            lambda on: [w.setVisible(on) for w in self.thr.values()]
        )
        for w in self.thr.values():
            w.setVisible(False)
        self.layout().addWidget(self.thr_box)

        self.prefix = QCheckBox("Prefix selected layers with their pattern")
        self.prefix.setChecked(True)
        self.layout().addWidget(self.prefix)
        note = QLabel(HELP)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        self.layout().addWidget(note)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.layout().addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.layout().addWidget(self.status)

        buttons = QHBoxLayout()
        self.btn_run = QPushButton("Classify")
        self.btn_table = QPushButton("Save table")
        self.btn_corr = QPushButton("Save correlations")
        self.btn_all = QPushButton("Save all (npz)")
        for b in (self.btn_table, self.btn_corr, self.btn_all):
            b.setEnabled(False)
        self.btn_run.clicked.connect(self.run)
        self.btn_table.clicked.connect(self.save_table)
        self.btn_corr.clicked.connect(self.save_correlations)
        self.btn_all.clicked.connect(self.save_all)
        for b in (self.btn_run, self.btn_table, self.btn_corr, self.btn_all):
            buttons.addWidget(b)
        self.layout().addLayout(buttons)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c[0] for c in COLUMNS])
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.layout().addWidget(self.table, 1)
        self.partners = QPlainTextEdit()
        self.partners.setReadOnly(True)
        self.partners.setMaximumHeight(130)
        self.partners.setPlaceholderText(
            "Select a row to list the ions that co-localize with it")
        self.layout().addWidget(self.partners)

    # ------------------------------------------------------------------
    def _collect(self):
        """Images, names, mzs and where each came from."""
        sel = self.selection
        ny, nx = self.shape
        images, names, mzs, origin, skipped = [], [], [], [], 0
        targeted = getattr(sel, "last_targeted", None)
        if self.use_targeted.isChecked() and targeted:
            for i, row in enumerate(targeted["rows"]):
                images.append(np.asarray(targeted["images"][i], dtype=float))
                label = f"m/z {row['m/z']:.4f}"
                names.append(f"{label} {row['name']}".strip()
                             if row.get("name") else label)
                mzs.append(float(row["m/z"]))
                origin.append(("stack", i))
        if self.use_layers.isChecked():
            factor = max(int(getattr(sel, "SCALE_FACTOR", 1) or 1), 1)
            for layer in sel.viewer.layers.selection:
                if not sel._in_active_dataset(layer):
                    continue
                data = getattr(layer, "data", None)
                if getattr(layer, "ndim", 0) != 2 or data is None:
                    continue
                data = np.asarray(data)
                if data.shape == (ny, nx):
                    img = data
                elif data.shape == (ny * factor, nx * factor):
                    img = data[::factor, ::factor]  # undo nearest upscaling
                else:
                    skipped += 1
                    continue
                images.append(img.astype(float))
                names.append(PREFIX.sub("", layer.name))
                mz = (layer.metadata or {}).get("mz")
                mzs.append(None if mz is None else float(mz))
                origin.append(("layer", layer))
        return images, names, mzs, origin, skipped

    def run(self):
        sel = self.selection
        ms = sel.ms_object
        images, names, mzs, origin, skipped = self._collect()
        if len(images) < 3:
            self.status.setText(
                f"Need at least 3 ion images (found {len(images)}"
                + (f"; {skipped} layers with another size were ignored"
                   if skipped else "") + ").")
            return
        labels = None
        seg = getattr(sel, "last_segmentation", None)
        if seg is not None and seg.labels.shape == self.shape:
            labels = seg.labels
        use_segments = self.mask_mode.currentData() == "segments"
        mask = pt.tissue_mask(ms.coordinates, self.shape,
                              labels if use_segments else None)
        thresholds = {k: w.value() for k, w in self.thr.items()}
        thresholds["min_pixels"] = int(thresholds["min_pixels"])
        params = dict(
            group_method=self.group_method.currentData(),
            k=self.k.value() or None,
            corr_method=self.corr.currentData(),
            seed=self.seed.value(),
            normalization=f"spectra normalization: "
                          f"{getattr(ms, 'norm_type', 'unknown')}; ion images "
                          "as extracted/displayed",
        )
        self.origin, self.skipped, self.mask = origin, skipped, mask
        self.btn_run.setEnabled(False)
        self.progress.setRange(0, 0)
        self.status.setText(f"Analysing {len(images)} images...")
        worker = _run(np.stack(images), names, mzs, mask, labels, thresholds,
                      params)
        worker.returned.connect(self._done)
        worker.errored.connect(self._failed)
        worker.start()

    def _failed(self, error):
        self.btn_run.setEnabled(True)
        self.progress.setRange(0, 1)
        self.status.setText(f"Failed: {error}")

    def _done(self, result):
        self.btn_run.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.result = result
        meta = result.metadata
        counts = ", ".join(f"{n} {c}" for c, n in
                           meta["pattern_counts"].items() if n)
        text = f"{meta['n_images']} images, mask {meta['mask']}: {counts}"
        if meta["n_groups"]:
            text += f"; {meta['n_groups']} co-localization groups"
        if meta["n_ungrouped"]:
            text += f" ({meta['n_ungrouped']} ions without variance not grouped)"
        if self.skipped:
            text += (f"; {self.skipped} selected layers ignored "
                     "(size does not match the dataset)")
        self.status.setText(text)
        for b in (self.btn_table, self.btn_corr, self.btn_all):
            b.setEnabled(True)
        self._fill_table()
        self._show_layers()

    # ------------------------------------------------------------------
    def _fill_table(self):
        rows = self.result.rows
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, (_, key) in enumerate(COLUMNS):
                value = row.get(key)
                item = NumItem(_fmt(value))
                item.setData(Qt.ItemDataRole.UserRole + 1, value)
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, r)
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()

    def _show_layers(self):
        sel = self.selection
        viewer = sel.viewer
        factor = getattr(sel, "SCALE_FACTOR", None) or max(
            int(math.sqrt(5000000 / (self.shape[0] * self.shape[1]))), 1)
        sel.SCALE_FACTOR = factor
        tag = sel.dataset_tag
        extra = ({"dataset": tag, "dataset_name": sel.active_dataset.name}
                 if tag else {})
        for old in [l for l in viewer.layers
                    if l.name.startswith("Pattern: ")
                    and layer_dataset(l) in (None, tag)]:
            viewer.layers.remove(old)
        images = self._images_for_composite()
        for cls in pt.PATTERNS:
            members = [i for i, r in enumerate(self.result.rows)
                       if r["pattern"] == cls]
            if not members:
                continue
            comp = np.zeros(self.shape)
            for i in members:
                img = np.where(self.mask, images[i], 0.0)
                top = img.max()
                if top > 0:
                    comp = np.maximum(comp, img / top)
            viewer.add_image(
                comp, name=layer_name(f"Pattern: {cls} (n={len(members)})",
                                      tag),
                colormap="magma", scale=(factor, factor),
                translate=((factor - 1) / 2.0,) * 2, visible=False,
                metadata={"pattern": cls, "ions": [self.result.names[i]
                                                   for i in members],
                          **extra},
            )
        if self.prefix.isChecked():
            for i, row in enumerate(self.result.rows):
                kind, ref = self.origin[i]
                if kind == "layer":
                    ref.name = f"[{row['pattern']}] {self.result.names[i]}"
                    ref.metadata["pattern"] = row["pattern"]

    def _images_for_composite(self):
        sel = self.selection
        targeted = getattr(sel, "last_targeted", None)
        out = []
        for kind, ref in self.origin:
            if kind == "stack":
                out.append(np.asarray(targeted["images"][ref], dtype=float))
            else:
                data = np.asarray(ref.data, dtype=float)
                f = max(int(getattr(sel, "SCALE_FACTOR", 1) or 1), 1)
                out.append(data if data.shape == self.shape else data[::f, ::f])
        return out

    # ------------------------------------------------------------------
    def _row_selected(self):
        items = self.table.selectedItems()
        if not items or self.result is None:
            return
        idx = self.table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        res = self.result
        top = pt.top_colocalized(idx, res.corr, res.names, res.trend_corr,
                                 n=8, n_used=res.n_used)
        lines = [f"Co-localized with {res.names[idx]} "
                 f"({res.metadata['correlation']}; no p-values)"]
        lines += [
            f"  r={t['r']:.2f}  trend-corrected r="
            + ("n/a" if t["trend_corrected_r"] is None
               else f"{t['trend_corrected_r']:.2f}")
            + f"  pixels={t['n_pixels']}  {t['name']}" for t in top
        ] or ["  no defined correlations"]
        self.partners.setPlainText("\n".join(lines))
        kind, ref = self.origin[idx]
        viewer = self.selection.viewer
        try:
            if kind == "layer":
                viewer.layers.selection.select_only(ref)
                ref.visible = True
            else:
                stack = [l for l in viewer.layers
                         if l.name == layer_name(
                             "Targeted ions", self.selection.dataset_tag)]
                if stack:
                    viewer.layers.selection.select_only(stack[0])
                    viewer.dims.set_current_step(0, int(ref))
        except Exception:  # layer may have been removed meanwhile
            pass

    # ------------------------------------------------------------------
    def save_table(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save table", "spatial_patterns.csv", "CSV (*.csv)")
        if not path:
            return
        rows = self.result.rows
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def save_correlations(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save correlations", "colocalization.csv", "CSV (*.csv)")
        if not path:
            return
        res = self.result
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([""] + res.names)
            for name, row in zip(res.names, res.corr):
                w.writerow([name] + [f"{v:.4f}" for v in row])

    def save_all(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save all", "spatial_patterns.npz", "NumPy archive (*.npz)")
        if not path:
            return
        res = self.result
        np.savez_compressed(
            path, corr=res.corr, n_used=res.n_used, trend_corr=res.trend_corr,
            names=np.array(res.names), mask=self.mask,
            rows=json.dumps(res.rows, default=str),
            metadata=json.dumps(res.metadata, default=str))
        QMessageBox.information(self, "Saved", f"Saved {path}")
