"""Window for extracting ion images of all (top N) database targets."""
import csv
import math

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QCheckBox,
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

from ._datasets import layer_name
from ._isobars import find_interferences
from ._plot_utils import ppm_to_da
from ._targeted import (
    batch_ion_images,
    rank_targets,
    split_by_range,
    table_rows,
)

CHUNK = 50  # pixels processed between progress updates


@thread_worker
def _extract(spectra, coordinates, targets_mz, tol, unit, shape):
    """Generator worker: yields progress (0-1), returns the image stack."""
    images = np.zeros((len(targets_mz),) + tuple(shape))
    n = len(spectra)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        images += batch_ion_images(
            spectra[start:stop], coordinates[start:stop],
            targets_mz, tol, unit, shape=shape,
        )
        yield stop / n
    return images


class TargetedWindow(QWidget):
    """
    Extract ion images for the currently selected database ions (with the
    selected adduct) and show them in napari as one stack or as layers.

    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ms_object, modified_metabolites and the viewer
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.setWindowTitle("Targeted ion images")
        self.rows = []
        self.images = None
        self.setLayout(QVBoxLayout())

        n_targets = len(selection.modified_metabolites)
        self.layout().addWidget(
            QLabel(f"{n_targets} database ions with adduct "
                   f"'{selection.combobox_adduct.currentText()}'")
        )

        form = QFormLayout()
        self.tol = QLineEdit("0.1")
        self.tol.setValidator(QDoubleValidator(0.0, 1e6, 6))
        self.unit = QComboBox()
        self.unit.addItems(["Da", "ppm"])
        tol_row = QHBoxLayout()
        tol_row.addWidget(self.tol)
        tol_row.addWidget(self.unit)
        self.top_n = QSpinBox()
        self.top_n.setRange(1, 1000)
        self.top_n.setValue(min(100, max(n_targets, 1)))
        self.top_n.setToolTip(
            "Only the best N ions are displayed (memory and speed)."
        )
        self.rank_by = QComboBox()
        self.rank_by.addItems(["total intensity", "pixel coverage"])
        self.output = QComboBox()
        self.output.addItems(["One stack with slider", "One layer per ion"])
        self.rp = QLineEdit("")
        self.rp.setPlaceholderText("unknown")
        self.rp.setValidator(QDoubleValidator(0.0, 1e8, 0))
        self.rp.setToolTip(
            "Resolving power at m/z 200 (e.g. 120000 for an Orbitrap at 120k;"
            " scaled with 1/sqrt(m/z)). Used to flag database ions that "
            "cannot be separated from a neighbour (isobars). Empty: only "
            "neighbours within twice the tolerance are flagged."
        )
        form.addRow("Tolerance (±)", tol_row)
        form.addRow("Resolving power @200", self.rp)
        form.addRow("Show top N ions", self.top_n)
        form.addRow("Rank by", self.rank_by)
        form.addRow("Display as", self.output)
        self.show_empty = QCheckBox("Show ions without signal")
        self.show_empty.setToolTip(
            "Off: ions whose image is empty are left out of the list"
        )
        form.addRow("", self.show_empty)
        self.layout().addLayout(form)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.layout().addWidget(self.progress)
        self.status = QLabel("")
        self.layout().addWidget(self.status)

        buttons = QHBoxLayout()
        self.btn_run = QPushButton("Extract")
        self.btn_csv = QPushButton("Save table (CSV)")
        self.btn_images = QPushButton("Save images")
        self.btn_error = QPushButton("Mass error…")
        self.btn_error.setToolTip(
            "Per-pixel mass error of the ion shown (map, histogram, error "
            "vs intensity)."
        )
        self.btn_error.setEnabled(False)
        self.btn_error.clicked.connect(self.open_mass_error)
        self.btn_csv.setEnabled(False)
        self.btn_images.setEnabled(False)
        self.btn_run.clicked.connect(self.run)
        self.btn_csv.clicked.connect(self.save_table)
        self.btn_images.clicked.connect(self.save_images)
        for b in (self.btn_run, self.btn_csv, self.btn_images, self.btn_error):
            buttons.addWidget(b)
        self.layout().addLayout(buttons)

    # ------------------------------------------------------------------
    def run(self):
        sel = self.selection
        if not sel.modified_metabolites:
            self.status.setText("No database ions: select a database first.")
            return
        try:
            tol = float(self.tol.text().replace(",", "."))
        except ValueError:
            self.status.setText("Enter a valid tolerance.")
            return
        ms = sel.ms_object
        keys = list(sel.modified_metabolites)  # m/z keys as text
        rng = getattr(ms, "mz_range", None)
        if rng is not None:
            margin = tol if self.unit.currentText() == "Da" else \
                ppm_to_da(rng[1], tol)
            inside, outside = split_by_range(keys, rng, margin)
        else:
            inside, outside = list(range(len(keys))), []
        self.targets = [keys[i] for i in inside]
        self.n_outside = len(outside)
        self.range_text = (
            f"{rng[0]:.1f}-{rng[1]:.1f}" if rng is not None else "?"
        )
        if not self.targets:
            self.status.setText(
                f"All {len(keys)} ions are outside the acquired m/z range "
                f"{self.range_text}."
            )
            return
        self.n_pixels = ms.num_spectra
        self.shape = (
            int(max(c[1] for c in ms.coordinates)),
            int(max(c[0] for c in ms.coordinates)),
        )
        self.btn_run.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Extracting...")
        worker = _extract(
            ms.get_all_spectra(), ms.coordinates,
            [float(t) for t in self.targets],
            tol, self.unit.currentText(), self.shape,
        )
        worker.yielded.connect(lambda f: self.progress.setValue(int(f * 100)))
        worker.returned.connect(self._done)
        worker.errored.connect(self._failed)
        worker.start()

    def _failed(self, error):
        self.btn_run.setEnabled(True)
        self.status.setText(f"Failed: {error}")

    def _done(self, images):
        self.btn_run.setEnabled(True)
        self.progress.setValue(100)
        sel = self.selection
        by = "coverage" if self.rank_by.currentText() == "pixel coverage" \
            else "total"
        _, _, total, coverage = rank_targets(images, by=by, top_n=0)
        has_signal = total > 0
        pool = np.arange(len(images)) if self.show_empty.isChecked() \
            else np.flatnonzero(has_signal)
        n_empty = int((~has_signal).sum())
        key = coverage if by == "coverage" else total
        order = pool[np.argsort(-key[pool], kind="stable")]
        keep = order[: self.top_n.value()]
        dropped = len(order) - len(keep)
        self.images = images
        self.keep = keep
        interference = self._interference()
        self.rows = table_rows(
            keep, self.targets, sel.modified_metabolites,
            sel.combobox_adduct.currentText(), total, coverage, self.n_pixels,
            interference,
        )
        msg = f"{len(keep)} ion images shown"
        extra = []
        if dropped:
            extra.append(f"{dropped} lower-ranked not shown")
        if n_empty and not self.show_empty.isChecked():
            extra.append(f"{n_empty} without signal hidden")
        if self.n_outside:
            extra.append(
                f"{self.n_outside} outside the acquired range "
                f"{self.range_text} skipped"
            )
        if extra:
            msg += " (" + "; ".join(extra) + ")"
        self.status.setText(msg)
        sel.last_targeted = {"images": images[keep], "rows": self.rows}
        self.btn_csv.setEnabled(bool(self.rows))
        self.btn_images.setEnabled(bool(self.rows))
        self.btn_error.setEnabled(bool(self.rows))
        n_flag = sum(1 for r in self.rows if r.get("interference"))
        if n_flag:
            self.status.setText(
                self.status.text() + f"; {n_flag} shown ions have "
                "duplicates, isomers or isobaric neighbours in the database "
                "(column 'interference' in the CSV): their image is a sum "
                "over these species"
            )
        if len(keep):
            self._show(images[keep])

    # ------------------------------------------------------------------
    def _interference(self):
        """key -> text, over ALL extracted targets (also those not shown)."""
        ann = self.selection.modified_metabolites
        entries = []
        for key in self.targets:
            for name, formula in (ann.get(key) or [("", "")]):
                entries.append((float(key), key, name, formula))
        try:
            tol = float(self.tol.text().replace(",", "."))
        except ValueError:
            tol = 5.0
        tol_ppm = tol if self.unit.currentText() == "ppm" else (
            tol / max(np.median([e[0] for e in entries]), 1.0) * 1e6)
        try:
            rp = float(self.rp.text().replace(",", ".")) or None
        except ValueError:
            rp = None
        found = find_interferences(
            [e[0] for e in entries], [e[2] for e in entries],
            [e[3] for e in entries], tol_ppm, rp)
        out = {}
        for e, f in zip(entries, found):
            if f["text"]:
                out[e[1]] = "; ".join(
                    dict.fromkeys([out.get(e[1], "")] + [f["text"]])
                ).strip("; ")
        return out

    def open_mass_error(self):
        from ._mass_error_window import MassErrorWindow

        viewer = self.selection.viewer
        cur = 0
        try:
            cur = int(viewer.dims.current_step[0])
        except Exception:
            pass
        self.mass_error_window = MassErrorWindow(
            self.selection, [r["m/z"] for r in self.rows],
            [self._label(i) for i in range(len(self.rows))], cur)
        self.selection._tag_title(self.mass_error_window)
        self.mass_error_window.show()

    def _label(self, i):
        r = self.rows[i]
        name = f" {r['name']}" if r["name"] else ""
        flag = " ⚠" if r.get("interference") else ""
        return f"#{r['rank']} m/z {r['m/z']:.4f}{name}{flag}"

    def _show(self, stack):
        sel = self.selection
        viewer = sel.viewer
        factor = max(int(math.sqrt(5000000 / stack[0].size)), 1)
        sel.SCALE_FACTOR = factor  # keeps cursor -> spectrum mapping valid
        scale = (factor, factor)
        tag = sel.dataset_tag
        extra = ({"dataset": tag, "dataset_name": sel.active_dataset.name}
                 if tag else {})
        # pixel centres line up with the upscaled ion images of display_image
        shift = (factor - 1) / 2.0
        translate = (shift, shift)
        if self.output.currentText() == "One layer per ion":
            for i, image in enumerate(stack):
                viewer.add_image(
                    image, name=layer_name(self._label(i), tag),
                    colormap="inferno",
                    scale=scale, translate=translate, visible=(i == 0),
                    metadata={"mz": self.rows[i]["m/z"], **extra},
                )
            return
        stack_name = layer_name("Targeted ions", tag)
        for old in [l for l in viewer.layers if l.name == stack_name]:
            viewer.layers.remove(old)
        layer = viewer.add_image(
            stack, name=stack_name, colormap="inferno",
            scale=(1,) + scale, translate=(0,) + translate,
            metadata={"mz_list": [r["m/z"] for r in self.rows], **extra},
        )

        def show_label(event=None):
            i = int(viewer.dims.current_step[0])
            if 0 <= i < len(self.rows):
                viewer.text_overlay.text = self._label(i)
                viewer.text_overlay.visible = True

        viewer.dims.events.current_step.connect(show_label)
        layer.events.visible.connect(
            lambda e: setattr(viewer.text_overlay, "visible", layer.visible)
        )
        show_label()

    # ------------------------------------------------------------------
    def save_table(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save table", "targeted_ions.csv", "CSV (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def save_images(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save images", "targeted_ions.npz", "NumPy archive (*.npz)"
        )
        if not path:
            return
        np.savez_compressed(
            path,
            images=self.images[self.keep],
            mz=np.array([r["m/z"] for r in self.rows]),
            names=np.array([r["name"] for r in self.rows]),
        )
        QMessageBox.information(self, "Saved", f"Saved {len(self.rows)} images")
