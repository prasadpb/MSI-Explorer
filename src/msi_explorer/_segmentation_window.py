"""Window to run unsupervised segmentation and show it in napari."""
import csv
import json
import math

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import _segmentation as seg
from ._datasets import layer_name

HELP = (
    "Segments are descriptive, data-driven partitions of the pixels; k is "
    "your choice (the k scan is only a heuristic). Marker m/z are bin "
    "centres ranked by fold change and are circular by construction: they "
    "describe segments, they do not test differences."
)


@thread_worker
def _run_segment(spectra, coordinates, params):
    return seg.segment(spectra, coordinates, **params)


@thread_worker
def _run_scan(spectra, coordinates, params):
    return seg.scan_k(spectra, coordinates, **params)


class SegmentationWindow(QWidget):
    """
    Segment the loaded dataset (PCA + k-means, spatially-aware Ward, NMF)
    and add the result to napari as a labels layer.

    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ms_object, viewer and SCALE_FACTOR
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.result = None
        self.setWindowTitle("Segmentation")
        self.setLayout(QVBoxLayout())
        ms = selection.ms_object
        rng = getattr(ms, "mz_range", None) or (100.0, 1000.0)

        form = QFormLayout()
        self.method = QComboBox()
        for key in seg.METHODS:
            self.method.addItem(seg.METHOD_LABELS[key], key)
        self.method.setToolTip(
            "PCA + k-means: fast baseline, ignores pixel positions.\n"
            "Spatially-aware Ward: merges neighbouring pixels only, gives "
            "contiguous segments.\nNMF: parts-based components, each pixel "
            "takes its dominant component."
        )
        self.k = QSpinBox()
        self.k.setRange(2, 30)
        self.k.setValue(4)
        self.k.setToolTip("Number of segments (NMF: components)")
        self.n_pc = QSpinBox()
        self.n_pc.setRange(2, 50)
        self.n_pc.setValue(10)
        self.n_pc.setToolTip("Principal components used by k-means / Ward")
        self.mz_lo = self._line(f"{rng[0]:.2f}")
        self.mz_hi = self._line(f"{rng[1]:.2f}")
        mz_row = QHBoxLayout()
        mz_row.addWidget(self.mz_lo)
        mz_row.addWidget(QLabel("to"))
        mz_row.addWidget(self.mz_hi)
        self.bin_width = self._line("0.1")
        self.unit = QComboBox()
        self.unit.addItems(["Da", "ppm"])
        bin_row = QHBoxLayout()
        bin_row.addWidget(self.bin_width)
        bin_row.addWidget(self.unit)
        self.norm = QComboBox()
        self.norm.addItems(["tic", "l2", "none"])
        self.norm.setToolTip(
            "tic: sum of binned intensities; l2: Euclidean norm; none. "
            "Pixels with zero norm are excluded."
        )
        self.transform = QComboBox()
        self.transform.addItems(["sqrt", "log1p", "none"])
        self.min_occ = self._line("1.0")
        self.min_occ.setToolTip("Keep bins present in at least this % of pixels")
        self.max_feat = QSpinBox()
        self.max_feat.setRange(20, 20000)
        self.max_feat.setValue(2000)
        self.max_feat.setToolTip("Then keep this many bins of highest variance")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        form.addRow("Method", self.method)
        form.addRow("Segments (k)", self.k)
        form.addRow("PCs (k-means / Ward)", self.n_pc)
        form.addRow("m/z window", mz_row)
        form.addRow("Bin width", bin_row)
        form.addRow("Normalization", self.norm)
        form.addRow("Transform", self.transform)
        form.addRow("Min. pixel occupancy (%)", self.min_occ)
        form.addRow("Max. features", self.max_feat)
        form.addRow("Random seed", self.seed)
        self.layout().addLayout(form)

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
        self.btn_run = QPushButton("Segment")
        self.btn_scan = QPushButton("Scan k (2-8)")
        self.btn_labels = QPushButton("Save labels")
        self.btn_markers = QPushButton("Save markers")
        self.btn_labels.setEnabled(False)
        self.btn_markers.setEnabled(False)
        self.btn_run.clicked.connect(self.run)
        self.btn_scan.clicked.connect(self.scan)
        self.btn_labels.clicked.connect(self.save_labels)
        self.btn_markers.clicked.connect(self.save_markers)
        for b in (self.btn_run, self.btn_scan, self.btn_labels,
                  self.btn_markers):
            buttons.addWidget(b)
        self.layout().addLayout(buttons)

    @staticmethod
    def _line(text):
        edit = QLineEdit(text)
        edit.setValidator(QDoubleValidator(0.0, 1e7, 6))
        return edit

    # ------------------------------------------------------------------
    def _params(self):
        def num(edit):
            return float(edit.text().replace(",", "."))

        return dict(
            method=self.method.currentData(),
            mz_range=(num(self.mz_lo), num(self.mz_hi)),
            bin_width=num(self.bin_width),
            unit=self.unit.currentText(),
            normalization=self.norm.currentText(),
            transform=self.transform.currentText(),
            min_occupancy=num(self.min_occ) / 100.0,
            max_features=self.max_feat.value(),
            n_components=self.n_pc.value(),
            seed=self.seed.value(),
        )

    def _start(self, worker, done, text):
        self.btn_run.setEnabled(False)
        self.btn_scan.setEnabled(False)
        self.progress.setRange(0, 0)  # busy
        self.status.setText(text)
        worker.returned.connect(done)
        worker.errored.connect(self._failed)
        worker.start()

    def _finish(self):
        self.btn_run.setEnabled(True)
        self.btn_scan.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)

    def _failed(self, error):
        self._finish()
        self.status.setText(f"Failed: {error}")

    def run(self):
        try:
            params = self._params()
        except ValueError:
            self.status.setText("Enter valid numbers.")
            return
        params["k"] = self.k.value()
        ms = self.selection.ms_object
        self._start(
            _run_segment(ms.get_all_spectra(), ms.coordinates, params),
            self._done, "Segmenting...",
        )

    def scan(self):
        try:
            params = self._params()
        except ValueError:
            self.status.setText("Enter valid numbers.")
            return
        params["ks"] = list(range(2, 9))
        ms = self.selection.ms_object
        self._start(
            _run_scan(ms.get_all_spectra(), ms.coordinates, params),
            self._scanned, "Scanning k...",
        )

    # ------------------------------------------------------------------
    def _scanned(self, scores):
        self._finish()
        method = self.method.currentData()
        name = ("reconstruction error (lower = better; look for an elbow)"
                if method == "nmf" else "silhouette (higher = better)")
        parts = [f"k={k}: {v:.3f}" if v is not None else f"k={k}: n/a"
                 for k, v in scores]
        self.status.setText(f"{name}\n" + "   ".join(parts) +
                            "\nA heuristic aid; the choice of k stays yours.")

    def _done(self, result):
        self._finish()
        self.result = result
        self.selection.last_segmentation = result
        meta = result.metadata
        sizes = ", ".join(f"{s}: {n}" for s, n in
                          sorted(meta["segment_sizes"].items()))
        crit = meta["criterion"]
        text = (f"{meta['method_label']}, k={meta['k']}; pixels per segment "
                f"({sizes}); {meta['n_features']} features; "
                f"{meta['normalization']} + {meta['transform']}")
        if crit is not None:
            text += f"; {meta['criterion_name']} {crit:.3f}"
        if meta["n_pixels_excluded_no_signal"]:
            text += (f"; {meta['n_pixels_excluded_no_signal']} pixels "
                     "without signal in the window left unlabelled")
        if meta.get("nmf_converged") is False:
            text += "; NMF did not converge (maximum iterations reached)"
        if meta.get("n_graph_components", 1) > 1:
            text += (f"; {meta['n_graph_components']} disconnected pixel "
                     "groups (linked by the algorithm)")
        self.status.setText(text)
        self.btn_labels.setEnabled(True)
        self.btn_markers.setEnabled(True)
        self._show(result)

    def _show(self, result):
        sel = self.selection
        viewer = sel.viewer
        meta = result.metadata
        factor = getattr(sel, "SCALE_FACTOR", None) or max(
            int(math.sqrt(5000000 / result.labels.size)), 1)
        sel.SCALE_FACTOR = factor  # keeps cursor -> spectrum mapping valid
        scale = (factor, factor)
        shift = (factor - 1) / 2.0  # align with upscaled ion images
        translate = (shift, shift)
        tag = sel.dataset_tag
        extra = ({"dataset": tag, "dataset_name": sel.active_dataset.name}
                 if tag else {})
        name = layer_name(f"Segments: {meta['method_label']} k={meta['k']}",
                          tag)
        for old in [l for l in viewer.layers if l.name == name]:
            viewer.layers.remove(old)
        viewer.add_labels(result.labels, name=name, scale=scale,
                          translate=translate,
                          metadata={"segmentation": meta, **extra})
        map_name = layer_name(
            ("NMF components" if meta["method"] == "nmf" else "PC scores")
            + f" ({meta['method_label']})", tag)
        for old in [l for l in viewer.layers if l.name == map_name]:
            viewer.layers.remove(old)
        maps = np.nan_to_num(result.maps, nan=0.0)
        viewer.add_image(maps, name=map_name, colormap="viridis",
                         scale=(1,) + scale, translate=(0,) + translate,
                         visible=False, metadata=dict(extra))

    # ------------------------------------------------------------------
    def save_labels(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save labels", "segmentation.npz", "NumPy archive (*.npz)")
        if not path:
            return
        r = self.result
        np.savez_compressed(path, labels=r.labels, maps=r.maps,
                            map_names=np.array(r.map_names),
                            metadata=json.dumps(r.metadata, default=str))
        QMessageBox.information(self, "Saved", f"Saved {path}")

    def save_markers(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save markers", "segment_markers.csv", "CSV (*.csv)")
        if not path or not self.result.markers:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.result.markers[0]))
            writer.writeheader()
            writer.writerows(self.result.markers)
        QMessageBox.information(self, "Saved", f"Saved {path}")
