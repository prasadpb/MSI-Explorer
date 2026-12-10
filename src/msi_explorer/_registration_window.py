"""Window for landmark registration of an optical image to the MSI grid."""
import math
import os

import cv2
import imageio.v3 as iio
import numpy as np
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import Qt

from . import _registration as rg
from ._summary import dataset_summary

MAX_PIXELS = 100_000_000
HELP = (
    "1 Load the optical image, 2 show the TIC image, 3 add landmark layers "
    "and click the same features in both (point i of one layer pairs with "
    "point i of the other; use >= 4, spread over the tissue), 4 Fit, 5 Apply. "
    "Trust the leave-one-out error, not the fit residual. The overlay and the "
    "region map are interpolated/sampled: for display and ROI definition only."
)


def _to_uint8(image):
    """Optical image -> uint8 grey or RGB (documented 0.5-99.5 % stretch for
    deeper images)."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.ndim == 3 and a.shape[-1] == 2:
        a = a[..., 0]
    if a.dtype == np.uint8:
        return a
    a = a.astype(float)
    lo, hi = np.percentile(a, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


class RegistrationWindow(QWidget):
    """
    Register an optical image to the MSI grid with landmark pairs, overlay
    it in napari, map optical regions to MSI pixels and export overlays.

    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ms_object, viewer and SCALE_FACTOR
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.reg = None
        self.optical = None
        self.optical_info = {}
        self.setWindowTitle("Optical image registration")
        self.resize(560, 760)
        ms = selection.ms_object
        self.msi_shape = (int(max(c[1] for c in ms.coordinates)),
                          int(max(c[0] for c in ms.coordinates)))
        try:
            self.pixel_um = rg.pixel_size_um(dataset_summary(ms))
        except Exception:
            self.pixel_um = None
        self.setLayout(QVBoxLayout())
        note = QLabel(HELP)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        self.layout().addWidget(note)

        row1 = QHBoxLayout()
        self.btn_load = QPushButton("1 Load optical image")
        self.btn_tic = QPushButton("2 Show TIC image")
        self.btn_points = QPushButton("3 Add landmark layers")
        for b, f in ((self.btn_load, self.load_optical),
                     (self.btn_tic, self.show_tic),
                     (self.btn_points, self.add_landmark_layers)):
            b.clicked.connect(f)
            row1.addWidget(b)
        self.layout().addLayout(row1)

        form = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItem("Affine (>= 3 landmarks)", ("affine", False))
        self.kind.addItem("Similarity: rotation, scale, shift (>= 2)",
                          ("similarity", False))
        self.kind.addItem("Similarity, allow mirrored slide",
                          ("similarity", True))
        form.addRow("Model", self.kind)
        self.layout().addLayout(form)
        row2 = QHBoxLayout()
        self.btn_fit = QPushButton("4 Fit")
        self.btn_apply = QPushButton("5 Apply to optical layer")
        self.btn_fit.clicked.connect(self.fit)
        self.btn_apply.clicked.connect(self.apply)
        self.btn_apply.setEnabled(False)
        row2.addWidget(self.btn_fit)
        row2.addWidget(self.btn_apply)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(60)
        self.opacity.valueChanged.connect(self._opacity)
        row2.addWidget(QLabel("Opacity"))
        row2.addWidget(self.opacity)
        self.layout().addLayout(row2)

        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(150)
        self.layout().addWidget(self.report)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Pair", "Fit residual (px)", "Leave-one-out (px)", "LOO (um)"])
        self.layout().addWidget(self.table, 1)

        roi = QFormLayout()
        self.coverage = QDoubleSpinBox()
        self.coverage.setRange(0.05, 1.0)
        self.coverage.setSingleStep(0.05)
        self.coverage.setValue(0.5)
        self.coverage.setToolTip(
            "Fraction of an MSI pixel footprint that must lie in the region")
        self.erode = QSpinBox()
        self.erode.setRange(0, 10)
        self.erode.setToolTip(
            "Remove this many MSI pixels from region boundaries "
            "(boundaries are uncertain by about the leave-one-out error)")
        roi.addRow("Min. footprint coverage", self.coverage)
        roi.addRow("Erode boundary (MSI px)", self.erode)
        self.layout().addLayout(roi)
        row3 = QHBoxLayout()
        self.btn_roi_layer = QPushButton("Optical ROI layer")
        self.btn_roi_map = QPushButton("Map optical ROI to MSI ROI")
        self.btn_roi_layer.clicked.connect(self.add_optical_roi)
        self.btn_roi_map.clicked.connect(self.map_roi)
        row3.addWidget(self.btn_roi_layer)
        row3.addWidget(self.btn_roi_map)
        self.layout().addLayout(row3)

        row4 = QHBoxLayout()
        self.export_layer = QComboBox()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self._refresh_layers)
        self.btn_export = QPushButton("Export overlay")
        self.btn_export.clicked.connect(self.export_overlay)
        row4.addWidget(self.export_layer, 1)
        row4.addWidget(self.btn_refresh)
        row4.addWidget(self.btn_export)
        self.layout().addLayout(row4)
        row5 = QHBoxLayout()
        self.btn_save = QPushButton("Save registration")
        self.btn_loadreg = QPushButton("Load registration")
        self.btn_save.clicked.connect(self.save)
        self.btn_loadreg.clicked.connect(self.load)
        row5.addWidget(self.btn_save)
        row5.addWidget(self.btn_loadreg)
        self.layout().addLayout(row5)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.layout().addWidget(self.status)
        self._refresh_layers()

    # ------------------------------------------------------------------
    @property
    def factor(self):
        sel = self.selection
        f = getattr(sel, "SCALE_FACTOR", None)
        if not f:
            f = max(int(math.sqrt(5000000 / (self.msi_shape[0]
                                             * self.msi_shape[1]))), 1)
            sel.SCALE_FACTOR = f
        return int(f)

    def _layer(self, name):
        for layer in self.selection.viewer.layers:
            if layer.name == name:
                return layer
        return None

    def _refresh_layers(self):
        self.export_layer.clear()
        for layer in self.selection.viewer.layers:
            if layer.name in ("Optical", "Optical ROI", "ROI", "colorbar") \
                    or layer.name.startswith("Landmarks"):
                continue
            data = getattr(layer, "data", None)
            if getattr(layer, "ndim", 0) == 2 and \
                    rg.layer_to_msi_grid(data, self.msi_shape) is not None:
                self.export_layer.addItem(layer.name)

    # ------------------------------------------------------------------
    def load_optical(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Optical image", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if not path:
            return
        try:
            img = iio.imread(path)
            if img.ndim == 4:  # multi-page / video: first frame
                img = img[0]
            if img.shape[0] * img.shape[1] > MAX_PIXELS:
                self.status.setText(
                    f"Image has {img.shape[0] * img.shape[1] / 1e6:.0f} Mpx; "
                    "please downsample it below 100 Mpx first.")
                return
            self.optical = _to_uint8(img)
            self.optical_info = {
                "file": os.path.basename(path), "sha256": rg.file_sha256(path),
                "shape": list(self.optical.shape[:2]),
            }
        except Exception as err:
            QMessageBox.warning(self, "Cannot read image", str(err))
            return
        viewer = self.selection.viewer
        old = self._layer("Optical")
        if old is not None:
            viewer.layers.remove(old)
        viewer.add_image(self.optical, name="Optical",
                         rgb=self.optical.ndim == 3)
        h, w = self.optical.shape[:2]
        self.status.setText(f"Loaded {self.optical_info['file']} ({w} x {h})")

    def show_tic(self):
        ms = self.selection.ms_object
        tic = rg.tic_image(ms.get_all_spectra(), ms.coordinates,
                           self.msi_shape)
        f = self.factor
        for old in [l for l in self.selection.viewer.layers
                    if l.name == "TIC (reference)"]:
            self.selection.viewer.layers.remove(old)
        self.selection.viewer.add_image(
            tic, name="TIC (reference)", colormap="gray", scale=(f, f),
            translate=((f - 1) / 2.0,) * 2)
        self.status.setText("TIC image added: use it to place MSI landmarks.")

    def add_landmark_layers(self):
        viewer = self.selection.viewer
        for name, color in (("Landmarks: MSI", "cyan"),
                            ("Landmarks: optical", "yellow")):
            if self._layer(name) is None:
                viewer.add_points(
                    np.empty((0, 2)), name=name, face_color=color, size=12,
                    ndim=2)
        self.status.setText(
            "Click the same features in both landmark layers, in the same "
            "order (select a layer, then use 'add points' mode).")

    # ------------------------------------------------------------------
    def _landmarks(self):
        lm_msi = self._layer("Landmarks: MSI")
        lm_opt = self._layer("Landmarks: optical")
        if lm_msi is None or lm_opt is None:
            raise ValueError("Add the landmark layers first (step 3).")
        a, b = np.asarray(lm_opt.data), np.asarray(lm_msi.data)
        if len(a) != len(b):
            raise ValueError(
                f"{len(a)} optical vs {len(b)} MSI landmarks: the layers "
                "need the same number of points.")
        # optical layer: data coordinates (the layer carries the optical
        # affine, so clicks are converted to optical pixels); MSI: world
        src = a[:, ::-1]
        dst = rg.world_rc_to_msi_xy(lm_msi.data_to_world(b)
                                    if hasattr(lm_msi, "data_to_world") else b,
                                    self.factor)
        return src, dst

    def fit(self):
        try:
            src, dst = self._landmarks()
            kind, flip = self.kind.currentData()
            self.reg = rg.fit_registration(
                src, dst, kind, flip, pixel_size_um=self.pixel_um,
                msi_shape=self.msi_shape, optical_info=self.optical_info)
        except ValueError as err:
            self.status.setText(str(err))
            return
        self._show_report()
        self.btn_apply.setEnabled(True)

    def _um(self, px):
        return None if px is None or not self.pixel_um else px * self.pixel_um

    def _show_report(self):
        r, d = self.reg, self.reg.decomposition
        lines = [
            f"Model: {r.kind}{' (mirror allowed)' if r.allow_reflection else ''}"
            f", {len(r.landmarks_msi)} landmark pairs",
            f"Fit residual RMSE: {r.rmse_px:.2f} MSI px",
        ]
        if r.loo_rmse_px is None:
            lines.append("Leave-one-out error: not estimable")
        else:
            um = self._um(r.loo_rmse_px)
            lines.append(f"Leave-one-out TRE (RMS): {r.loo_rmse_px:.2f} MSI px"
                         + (f" = {um:.0f} um" if um else ""))
        lines.append(
            f"Optical pixel = {d['scale_x']:.3f} x {d['scale_y']:.3f} MSI px; "
            f"rotation {d['rotation_deg']:.1f} deg; shear {d['shear']:.3f}"
            + ("; mirrored" if d["reflection"] else ""))
        lines += [f"WARNING: {w}" for w in r.warnings]
        self.report.setPlainText("\n".join(lines))
        self.table.setRowCount(len(r.residuals_px))
        for i, (res, loo) in enumerate(zip(r.residuals_px, r.loo_errors_px)):
            um = self._um(loo)
            for c, text in enumerate([
                    str(i + 1), f"{res:.2f}",
                    "n/a" if loo is None else f"{loo:.2f}",
                    "" if um is None else f"{um:.0f}"]):
                self.table.setItem(i, c, QTableWidgetItem(text))

    def apply(self):
        if self.reg is None:
            return
        opt = self._layer("Optical")
        if opt is None:
            self.status.setText("Load the optical image first.")
            return
        affine = rg.to_napari_affine(self.reg.T, self.factor)
        opt.affine = affine
        lm = self._layer("Landmarks: optical")
        if lm is not None:  # clicks on the registered image stay in optical px
            lm.affine = affine
        opt.opacity = self.opacity.value() / 100.0
        try:
            viewer = self.selection.viewer
            viewer.layers.move(viewer.layers.index(opt), 0)
        except Exception:
            pass
        self.status.setText(
            "Optical image registered into the ion-image space "
            f"(opacity {self.opacity.value()} %).")

    def _opacity(self, value):
        opt = self._layer("Optical")
        if opt is not None:
            opt.opacity = value / 100.0

    # ------------------------------------------------------------------
    def add_optical_roi(self):
        if self.optical is None:
            self.status.setText("Load the optical image first.")
            return
        viewer = self.selection.viewer
        if self._layer("Optical ROI") is None:
            h, w = self.optical.shape[:2]
            layer = viewer.add_labels(np.zeros((h, w), dtype=np.int32),
                                      name="Optical ROI")
            opt = self._layer("Optical")
            if opt is not None:
                layer.affine = opt.affine
        layer = self._layer("Optical ROI")
        viewer.layers.selection.select_only(layer)
        layer.mode = "paint"
        self.status.setText(
            "Paint regions on the optical image (use a new label number per "
            "region), then 'Map optical ROI to MSI ROI'.")

    def map_roi(self):
        layer = self._layer("Optical ROI")
        if self.reg is None or layer is None:
            self.status.setText("Fit a registration and paint an optical ROI "
                                "first.")
            return
        ms = self.selection.ms_object
        valid = np.zeros(self.msi_shape, dtype=bool)
        for c in ms.coordinates:
            valid[int(c[1]) - 1, int(c[0]) - 1] = True
        labels, info = rg.roi_to_msi_mask(
            np.asarray(layer.data), self.reg.T, self.msi_shape,
            min_coverage=self.coverage.value(), erode_px=self.erode.value(),
            valid=valid)
        f = self.factor
        big = np.kron(labels, np.ones((f, f), dtype=np.int32))
        viewer = self.selection.viewer
        old = self._layer("ROI")
        if old is not None:
            viewer.layers.remove(old)
        viewer.add_labels(big, name="ROI")
        try:
            self.selection.btn_roi_mean.show()
            self.selection.btn_select_roi.hide()
        except AttributeError:
            pass
        counts = ", ".join(f"region {k}: {n} px"
                           for k, n in info["n_pixels"].items()) or "none"
        text = (f"MSI ROI: {counts}; {info['n_partial']} boundary pixels "
                f"partly covered; {info['n_no_spectrum']} without spectrum "
                f"removed; {info['n_eroded']} eroded.")
        if self.reg.loo_rmse_px is not None:
            text += (f" Boundaries are uncertain by about "
                     f"{self.reg.loo_rmse_px:.1f} MSI px (LOO-TRE).")
        text += " 'Mean spectrum of ROI' averages all regions together."
        self.status.setText(text)

    # ------------------------------------------------------------------
    def export_overlay(self):
        if self.reg is None or self.optical is None:
            self.status.setText("Fit a registration and load the optical "
                                "image first.")
            return
        name = self.export_layer.currentText()
        layer = self._layer(name)
        if layer is None:
            self.status.setText("Choose a layer to export.")
            return
        grid = rg.layer_to_msi_grid(layer.data, self.msi_shape)
        kind = "labels" if layer.__class__.__name__ == "Labels" else "image"
        rgb, warped = rg.render_overlay(self.optical, grid, self.reg.T, kind,
                                        alpha=self.opacity.value() / 100.0)
        cv2.putText(rgb, "MSI layer warped to optical space - display only",
                    (8, rgb.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    max(rgb.shape[1] / 1800.0, 0.4), (255, 255, 255), 1,
                    cv2.LINE_AA)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save overlay", "overlay.png", "PNG (*.png);;TIFF (*.tif)")
        if not path:
            return
        iio.imwrite(path, rgb)
        np.savez_compressed(os.path.splitext(path)[0] + "_layer.npz",
                            warped=warped, matrix=self.reg.T)
        self.status.setText(f"Saved {path} (+ warped layer .npz). "
                            "Interpolated: for display, not quantification.")

    # ------------------------------------------------------------------
    def save(self):
        if self.reg is None:
            self.status.setText("Nothing to save: fit a registration first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save registration", "registration.json", "JSON (*.json)")
        if path:
            rg.save_registration(path, self.reg)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load registration", "", "JSON (*.json)")
        if not path:
            return
        try:
            reg = rg.load_registration(path)
        except Exception as err:
            QMessageBox.warning(self, "Cannot read registration", str(err))
            return
        msg = ""
        if reg.msi_shape and list(reg.msi_shape) != list(self.msi_shape):
            self.status.setText(
                f"Registration was made for an MSI grid of {reg.msi_shape}, "
                f"this dataset is {list(self.msi_shape)}: not loaded.")
            return
        if self.optical_info.get("sha256") and reg.optical.get("sha256") \
                and reg.optical["sha256"] != self.optical_info["sha256"]:
            msg = " Warning: a different optical image is loaded."
        self.reg = reg
        self._show_report()
        self.btn_apply.setEnabled(True)
        self.status.setText("Registration loaded." + msg)
