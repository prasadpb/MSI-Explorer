"""Mass error of one ion across pixels: map, histogram, error vs intensity."""
import math

import numpy as np
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.figure import Figure
from napari.qt.threading import thread_worker
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ._datasets import layer_name
from ._targeted import mass_error_map


@thread_worker(ignore_errors=True)
def _compute(spectra, coordinates, mz, search_ppm, shape):
    return mass_error_map(spectra, coordinates, mz, search_ppm, shape)


class MassErrorWindow(QWidget):
    """Per-pixel mass error of a chosen ion (centroid of the apex region
    inside the search window; truncated or weak peaks are excluded and
    counted)."""

    def __init__(self, selection, mz_list, labels, current=0):
        super().__init__()
        self.selection = selection
        self.setWindowTitle("Mass error across pixels")
        self.setLayout(QVBoxLayout())
        form = QFormLayout()
        self.combo = QComboBox()
        for mz, lab in zip(mz_list, labels):
            self.combo.addItem(lab, float(mz))
        if 0 <= current < self.combo.count():
            self.combo.setCurrentIndex(current)
        self.search = QLineEdit("10")
        self.search.setValidator(QDoubleValidator(0.5, 1000.0, 3))
        self.search.setToolTip(
            "Half-width (ppm) of the window in which the peak apex is "
            "searched. Peaks that touch the window edge are excluded: their "
            "centroid would be biased."
        )
        form.addRow("Ion", self.combo)
        form.addRow("Search window (± ppm)", self.search)
        self.layout().addLayout(form)
        row = QHBoxLayout()
        self.btn = QPushButton("Compute")
        self.btn.clicked.connect(self.compute)
        row.addWidget(self.btn)
        self.layout().addLayout(row)
        self.figure = Figure(figsize=(9, 3.2), dpi=100,
                             constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.layout().addWidget(self.canvas, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.layout().addWidget(self.status)
        self.resize(900, 420)

    def compute(self):
        sel = self.selection
        ms = sel.ms_object
        shape = (int(max(c[1] for c in ms.coordinates)),
                 int(max(c[0] for c in ms.coordinates)))
        self.mz = float(self.combo.currentData())
        self.btn.setEnabled(False)
        self.status.setText("Computing...")
        w = _compute(ms.get_all_spectra(), ms.coordinates, self.mz,
                     float(self.search.text().replace(",", ".")), shape)
        w.returned.connect(self._done)
        w.errored.connect(lambda e: (self.btn.setEnabled(True),
                                     self.status.setText(f"Failed: {e}")))
        w.start()

    def _done(self, res):
        self.btn.setEnabled(True)
        s = res["summary"]
        self._plot(res)
        self._add_layer(res)
        if "median_ppm" not in s:
            self.status.setText(
                f"Only {s['n_used']} usable pixels of {s['n_pixels']}: too "
                "few for statistics."
            )
            return
        self.status.setText(
            f"m/z {s['mz']:.4f}: {s['n_used']} of {s['n_pixels']} pixels "
            f"used ({s['n_excluded_low_intensity']} weak, "
            f"{s['n_excluded_truncated_at_window_edge']} truncated at the "
            f"window edge). Median {s['median_ppm']:+.2f} ppm, robust SD "
            f"{s['robust_sd_ppm']:.2f} ppm, 5-95 % "
            f"{s['p5_ppm']:+.2f} to {s['p95_ppm']:+.2f} ppm. "
            "Observation only: a shift can come from calibration, space "
            "charge, an isobaric neighbour or tissue height, not from the "
            "ion identity."
        )

    def _plot(self, res):
        fig = self.figure
        fig.clear()
        ppm = res["ppm"]
        v = ppm[np.isfinite(ppm)]
        ax1, ax2, ax3 = fig.subplots(1, 3)
        lim = max(float(np.nanpercentile(np.abs(v), 98)), 0.5) if v.size \
            else 1.0
        im = ax1.imshow(ppm, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax1.set_title("error (ppm)", fontsize=9)
        ax1.axis("off")
        fig.colorbar(im, ax=ax1, shrink=0.8)
        if v.size:
            ax2.hist(v, bins=60, color="#4a6fa5")
            ax2.axvline(0, color="k", lw=0.8)
        ax2.set_xlabel("ppm")
        ax2.set_ylabel("pixels")
        ax2.set_title("distribution", fontsize=9)
        used = res["used"]
        if used.any():
            ax3.hexbin(np.log10(res["intensity"][used]), ppm[used],
                       gridsize=40, bins="log", cmap="viridis", mincnt=1)
        ax3.set_xlabel("log10 apex intensity")
        ax3.set_ylabel("ppm")
        ax3.set_title("error vs intensity", fontsize=9)
        self.canvas.draw_idle()

    def _add_layer(self, res):
        sel = self.selection
        viewer = sel.viewer
        factor = max(int(math.sqrt(5000000 / res["ppm"].size)), 1)
        shift = (factor - 1) / 2.0
        tag = sel.dataset_tag
        name = layer_name(f"mass error ppm m/z {self.mz:.4f}", tag)
        for old in [l for l in viewer.layers if l.name == name]:
            viewer.layers.remove(old)
        ppm = res["ppm"]
        v = ppm[np.isfinite(ppm)]
        lim = max(float(np.nanpercentile(np.abs(v), 98)), 0.5) if v.size \
            else 1.0
        extra = ({"dataset": tag, "dataset_name": sel.active_dataset.name}
                 if tag else {})
        viewer.add_image(
            np.nan_to_num(ppm, nan=0.0), name=name,
            colormap="twilight_shifted",
            contrast_limits=(-lim, lim), scale=(factor, factor),
            translate=(shift, shift),
            metadata={"mz": self.mz, "kind": "mass_error_ppm", **extra},
        )
