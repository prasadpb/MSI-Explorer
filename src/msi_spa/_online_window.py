"""Window for annotating an m/z against online and local databases."""
import csv

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import _adducts as ad
from . import _annotate as an
from . import _online_db as db
from ._mean_spectrum import mean_spectrum
from ._plot_utils import layer_mz

COLUMNS = ["Formula", "Name", "Source", "ID", "Neutral mass", "Theor. m/z",
           "ppm", "Isotope check", "Evidence", "Source version", "Retrieved"]
HELP = (
    "Candidates are putative annotations from the mass (MSI level 3-4), not "
    "identifications. Isomers and isobars share an m/z; confirm with MS/MS, "
    "a standard or retention behaviour. ppm = (observed - theoretical) / "
    "theoretical. The isotope check can contradict a formula, not prove it."
)
HALOGENS = ("Cl", "Br", "F", "I")


@thread_worker
def _search(params, spectrum_spec):
    spectrum = None
    if spectrum_spec is not None:
        spectrum = spectrum_spec() if callable(spectrum_spec) else spectrum_spec
    cache = db.ResponseCache(db.default_cache_path()) if params["cache"] \
        else None
    fetch = db.HttpFetcher(cache=cache)
    return an.annotate_mz(
        params["mz"], params["adduct"], params["tol"], params["sources"],
        fetch, spectrum=spectrum, limits=params["limits"],
        include_formula_only=params["formula_only"])


class OnlineSearchWindow(QWidget):
    """
    Annotate one m/z with PubChem, ChEBI, LIPID MAPS and a local HMDB/LMDB
    index. Results are putative annotations with full provenance.

    Parameters
    ----------
    selection : SelectionWindow
        owner; provides ms_object, viewer, combobox_charge/adduct/mz and
        current_spectrum
    """

    def __init__(self, selection):
        super().__init__()
        self.selection = selection
        self.result = None
        self._mean = None
        self.setWindowTitle("Online database search")
        self.resize(1000, 640)
        self.setLayout(QVBoxLayout())
        note = QLabel(HELP)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        self.layout().addWidget(note)

        form = QFormLayout()
        self.mz = QLineEdit(self._initial_mz())
        self.polarity = QComboBox()
        self.polarity.addItems(["positive", "negative"])
        charge = getattr(selection, "combobox_charge", None)
        if charge is not None and charge.currentText() == "negative":
            self.polarity.setCurrentText("negative")
        self.adduct = QComboBox()
        self.polarity.currentTextChanged.connect(self._fill_adducts)
        self._fill_adducts()
        current = getattr(selection, "combobox_adduct", None)
        if current is not None and self.adduct.findText(
                current.currentText()) >= 0:
            self.adduct.setCurrentText(current.currentText())
        self.tol = QDoubleSpinBox()
        self.tol.setRange(0.1, 100.0)
        self.tol.setDecimals(1)
        self.tol.setValue(5.0)
        self.tol.setSuffix(" ppm")
        form.addRow("Observed m/z", self.mz)
        form.addRow("Polarity", self.polarity)
        form.addRow("Adduct", self.adduct)
        form.addRow("Tolerance", self.tol)
        self.layout().addLayout(form)

        row = QHBoxLayout()
        row.addWidget(QLabel("Also allow:"))
        self.halogens = {}
        for el in HALOGENS:
            box = QCheckBox(el)
            self.halogens[el] = box
            row.addWidget(box)
        self.formula_only = QCheckBox("list formulas without database entry")
        row.addWidget(self.formula_only)
        row.addStretch(1)
        self.layout().addLayout(row)

        src = QHBoxLayout()
        self.src_pubchem = QCheckBox("PubChem")
        self.src_chebi = QCheckBox("ChEBI")
        self.src_lipid = QCheckBox("LIPID MAPS")
        self.src_local = QCheckBox("HMDB/LMDB (local)")
        self.src_pubchem.setChecked(True)
        self.src_chebi.setChecked(True)
        self.src_local.setChecked(db.LocalIndexSource().available())
        for b in (self.src_pubchem, self.src_chebi, self.src_lipid,
                  self.src_local):
            src.addWidget(b)
        self.btn_import = QPushButton("Import HMDB/LMDB file...")
        self.btn_import.clicked.connect(self.import_local)
        src.addWidget(self.btn_import)
        src.addStretch(1)
        self.layout().addLayout(src)

        iso = QHBoxLayout()
        self.isotope = QComboBox()
        self.isotope.addItems(["No isotope check", "Mean spectrum (dataset)",
                               "Displayed spectrum"])
        self.use_cache = QCheckBox("use response cache")
        self.use_cache.setChecked(True)
        self.btn_clear = QPushButton("Clear cache")
        self.btn_clear.clicked.connect(self.clear_cache)
        iso.addWidget(QLabel("Isotope check on"))
        iso.addWidget(self.isotope)
        iso.addWidget(self.use_cache)
        iso.addWidget(self.btn_clear)
        iso.addStretch(1)
        self.layout().addLayout(iso)

        buttons = QHBoxLayout()
        self.btn_search = QPushButton("Search")
        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setEnabled(False)
        self.btn_search.clicked.connect(self.search)
        self.btn_export.clicked.connect(self.export)
        buttons.addWidget(self.btn_search)
        buttons.addWidget(self.btn_export)
        self.layout().addLayout(buttons)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.layout().addWidget(self.status)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(self._show_image)
        self.layout().addWidget(self.table, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(110)
        self.layout().addWidget(self.details)

    # ------------------------------------------------------------------
    def _initial_mz(self):
        sel = self.selection
        try:
            active = sel.viewer.layers.selection.active
            mz = layer_mz(getattr(active, "metadata", None),
                          sel._current_step())
        except Exception:
            mz = None
        if mz is None:
            box = getattr(sel, "combobox_mz", None)
            text = box.currentText() if box is not None else ""
            return text
        return f"{mz:.4f}"

    def _fill_adducts(self):
        self.adduct.clear()
        self.adduct.addItems(ad.POSITIVE if self.polarity.currentText()
                             == "positive" else ad.NEGATIVE)
        default = "M + H" if self.polarity.currentText() == "positive" \
            else "M - H"
        self.adduct.setCurrentText(default)

    def _sources(self):
        out = []
        if self.src_pubchem.isChecked():
            out.append(db.PubChemSource())
        if self.src_chebi.isChecked():
            out.append(db.ChebiSource())
        if self.src_lipid.isChecked():
            out.append(db.LipidMapsSource())
        if self.src_local.isChecked():
            out.append(db.LocalIndexSource())
        return out

    def _spectrum_source(self):
        mode = self.isotope.currentText()
        if mode == "Displayed spectrum":
            spec = getattr(self.selection, "current_spectrum", None)
            if spec is None:
                return None
            spec = np.asarray(spec)
            return (spec[0], spec[1])
        if mode == "Mean spectrum (dataset)":
            if self._mean is None:
                ms = self.selection.ms_object
                spectra = ms.get_all_spectra()

                def compute():
                    mz, mean, _ = mean_spectrum(spectra)
                    self._mean = (np.asarray(mz), np.asarray(mean))
                    return self._mean

                return compute
            return self._mean
        return None

    # ------------------------------------------------------------------
    def search(self):
        try:
            mz = float(self.mz.text().replace(",", "."))
            if mz <= 0:
                raise ValueError
        except ValueError:
            self.status.setText("Enter a valid m/z.")
            return
        sources = self._sources()
        if not sources:
            self.status.setText("Select at least one source.")
            return
        limits = {el: (0, 3) for el, b in self.halogens.items()
                  if b.isChecked()}
        try:
            params = dict(mz=mz, adduct=self.adduct.currentText(),
                          tol=self.tol.value(), sources=sources,
                          limits=limits, cache=self.use_cache.isChecked(),
                          formula_only=self.formula_only.isChecked())
            ad.parse_adduct(params["adduct"])
        except ValueError as err:
            self.status.setText(str(err))
            return
        self.observed_mz = mz
        self.btn_search.setEnabled(False)
        self.status.setText("Searching... (network access; this can take "
                            "a few seconds per source)")
        worker = _search(params, self._spectrum_source())
        worker.returned.connect(self._done)
        worker.errored.connect(self._failed)
        worker.start()

    def _failed(self, error):
        self.btn_search.setEnabled(True)
        self.status.setText(f"Failed: {error}")

    def _done(self, result):
        self.btn_search.setEnabled(True)
        self.result = result
        rows = []
        for c in result.candidates:
            iso = c.isotope.get("status", "") if c.isotope else ""
            if c.isotope and c.isotope.get("reason") and iso != "consistent":
                iso += f" ({c.isotope['reason']})"
            entries = c.entries or [None]
            for e in entries:
                rows.append([
                    c.formula, e["name"] if e else "(no database entry)",
                    e["source"] if e else "",
                    "; ".join(f"{k}: {v}" for k, v in e["ids"].items())
                    if e else "",
                    f"{c.neutral_mass:.5f}", f"{c.theoretical_mz:.5f}",
                    f"{c.ppm:+.2f}", iso, c.evidence.split(":")[0],
                    e["source_version"] if e else "",
                    e["retrieved"] if e else "",
                ])
        self._rows = rows
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        q = result.query
        n = len(result.candidates)
        text = (f"{n} candidate formula{'s' if n != 1 else ''} for m/z "
                f"{q['mz']:.4f} {q['adduct']} ({q['polarity']}), "
                f"±{q['tol_ppm']} ppm, neutral mass {q['neutral_mass']:.5f}")
        if result.errors:
            text += "\nNot available: " + "; ".join(
                f"{s}: {m}" for s, m in result.errors.items())
        if result.notes:
            text += "\n" + "; ".join(result.notes)
        self.status.setText(text)
        notes = [c.note for c in result.candidates if c.note]
        self.details.setPlainText(
            ("Several entries share a formula: " + an.ISOMER_NOTE + "\n"
             if notes else "") + "Evidence: " + an.LEVEL3 + " / " + an.LEVEL4)
        self.btn_export.setEnabled(bool(rows))

    def _show_image(self, *_):
        try:
            self.selection.display_image(f"{self.observed_mz:.4f}")
        except Exception as err:
            self.status.setText(f"Cannot show the ion image: {err}")

    # ------------------------------------------------------------------
    def import_local(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "HMDB / LMDB file (you downloaded it under its terms)", "",
            "Metabolite files (*.xml *.csv *.sdf)")
        if not path:
            return
        label, ok = _ask_label(self, path)
        if not ok:
            return
        try:
            info = db.import_local_database(path, db.default_index_path(),
                                            label)
        except Exception as err:
            QMessageBox.warning(self, "Import failed", f"{type(err).__name__}: "
                                f"{err}")
            return
        self.src_local.setChecked(True)
        self.status.setText(
            f"Imported {info['n_entries']} entries ({info['n_skipped']} "
            f"skipped) as '{info['label']}'. The file stays on this computer.")

    def clear_cache(self):
        db.ResponseCache(db.default_cache_path()).clear()
        self.status.setText("Response cache cleared.")

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export candidates", "annotation_candidates.csv",
            "CSV (*.csv)")
        if not path or self.result is None:
            return
        q = self.result.query
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for k, v in q.items():
                w.writerow([f"# {k}", v])
            for s, m in self.result.errors.items():
                w.writerow(["# source not available", f"{s}: {m}"])
            w.writerow(COLUMNS)
            w.writerows(self._rows)


def _ask_label(parent, path):
    from qtpy.QtWidgets import QInputDialog
    import os

    return QInputDialog.getText(
        parent, "Name this local database",
        "Label with the version (e.g. 'HMDB 5.0, downloaded 2024-03'):",
        text=os.path.basename(path))
