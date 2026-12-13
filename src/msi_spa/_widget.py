# from typing import TYPE_CHECKING
import warnings
import os

from qtpy.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QWidget,
    QComboBox,
    QLabel,
    QVBoxLayout,
    QScrollArea,
    QLineEdit,
    QMessageBox,
    QApplication,
    QGridLayout,
    QGroupBox,
    QCheckBox,
)
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap
import cv2
import numpy as np

from ._datasets import DatasetRegistry, layer_dataset
from ._selection import SelectionWindow
from ._metadata import MetadataWindow
from ._plot_utils import nearest_pixel
from ._reader import open_dialog, napari_get_reader

# if TYPE_CHECKING:
#     import napari


class MSI_Spa(QWidget):
    """
    The main widget of our application

    Attributes
    ----------
    viewer : Viewer
        The Napari viewer instance
    selection_window : QWidget
        The window handling the selection of m/z values
    metadata_window : QWidget
        The window handling the exporting of metadata
    ms_object : Maldi_MS
        Maldi_MS object holding the metadata
    analysis_window : QWidget
        The window handling the analysis of selected regions of interest

    Methods
    -------
    open_metadata()
        Opens a [MetadataWindow]
    open_file()
        Opens dialog for user to choose a file, passes data to selection_window
    analyze()
        Opens an [AnalysisWindow]
    """

    def __init__(self, napari_viewer):
        """
        Parameters
        ----------
        napari_viewer : Viewer
            The Napari viewer instance
        """
        super().__init__()
        self.viewer = napari_viewer
        from ._branding import apply_branding

        apply_branding(napari_viewer)
        self.registry = DatasetRegistry()

        ### QObjects
        
        # Logo
        filename = "logo.png"
        absolute_path = os.path.dirname(os.path.abspath(__file__))
        relative_path = os.path.join("ressources/",filename)
        path = os.path.join(absolute_path,relative_path)
        image = cv2.imread(path)
        scale = 300.0 / image.shape[1]  # keep the logo's aspect ratio
        rescaled_image = np.ascontiguousarray(cv2.resize(
            image, (300, max(1, int(round(image.shape[0] * scale))))))
        height, width, _ = rescaled_image.shape
        logo = QPixmap(QImage(rescaled_image.data, width, height, 3* width, QImage.Format.Format_BGR888))

        # Labels
        label_title = QLabel()
        label_title.setPixmap(logo)
        label_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label_scale = QLabel("Normalization:")
        label_noise_reduction = QLabel("Noise reduction:")
        label_hotspot_removal = QLabel("Hotspot removal:")
        self.label_reference = QLabel("Reference:")

        # Buttons
        self.btn_load_imzml = btn_load_imzml = QPushButton("Load imzML")
        btn_load_imzml.setStyleSheet('''
                                     QPushButton {
                                         font-size: 20px;
                                     }
                                ''')
        self.btn_view_metadata = QPushButton("View Metadata")
        self.btn_execute_preprocessing = QPushButton("Execute")
        btn_minimize_preprocessing = QPushButton("-")
        self.btn_maximize_preprocessing = QPushButton("+")

        self.btn_view_metadata.clicked.connect(self.open_metadata)
        btn_load_imzml.clicked.connect(self._open_file)
        self.btn_execute_preprocessing.clicked.connect(self.preprocess)
        btn_minimize_preprocessing.clicked.connect(self._hide_preprocessing)
        self.btn_maximize_preprocessing.clicked.connect(
            self._show_preprocessing
        )

        self.btn_view_metadata.setEnabled(False)
        self.btn_execute_preprocessing.setEnabled(False)

        # Comboboxes
        self.combobox_scale = QComboBox()
        self.combobox_scale.addItems(
            ["original", "tic", "rms", "median", "peak"]
        )
        self.combobox_scale.currentTextChanged.connect(
            self.toggle_reference_selection
        )

        # Lineedits
        self.lineedit_noise_reduction = QLineEdit()
        self.lineedit_noise_reduction.setText("0.01")
        self.lineedit_hotspot_removal = QLineEdit()
        self.lineedit_hotspot_removal.setText("99.99")
        self.lineedit_reference = QLineEdit()
        self.lineedit_reference.setPlaceholderText("M/Z")
        self.lineedit_reference.hide()
        self.label_reference.hide()

        # QCheckBox
        self.checkbox_noise_reduction = QCheckBox("")
        self.checkbox_hotspot_removal = QCheckBox("")

        # Groupboxes
        self.groupbox_preprocessing = QGroupBox()
        self.groupbox_preprocessing.setTitle("Preprocessing")
        preprocessing_layout = QGridLayout()
        preprocessing_layout.addWidget(btn_minimize_preprocessing, 0, 3)
        preprocessing_layout.addWidget(label_noise_reduction, 1, 0, 1, 1)
        preprocessing_layout.addWidget(self.lineedit_noise_reduction, 1, 1, 1, 2)
        preprocessing_layout.addWidget(self.checkbox_noise_reduction, 1, 3, 1, 1)
        preprocessing_layout.addWidget(label_scale, 2, 0, 1, 1)
        preprocessing_layout.addWidget(self.combobox_scale, 2, 1, 1, 2)
        preprocessing_layout.addWidget(label_hotspot_removal, 3, 0, 1, 1)
        preprocessing_layout.addWidget(self.lineedit_hotspot_removal, 3, 1, 1, 2)
        preprocessing_layout.addWidget(self.checkbox_hotspot_removal, 3, 3, 1, 1)
        preprocessing_layout.addWidget(self.btn_execute_preprocessing, 10, 1, 1, 1)
        
        self.groupbox_preprocessing.setLayout(preprocessing_layout)
        # self.groupbox_roi = QGroupBox()
        # self.groupbox_roi.setTitle("ROI")
        # self.groupbox_roi.setLayout(QHBoxLayout())
        # self.groupbox_roi.layout().addWidget(combobox_roi)
        # self.groupbox_roi.layout().addWidget(self.btn_analyze_roi)

        ### Organize objects via widgets
        # widget: parent widget of all content
        widget = QWidget()
        widget.setLayout(QVBoxLayout())
        
        widget.layout().addWidget(label_title)

        top_buttons = QWidget()
        top_buttons.setLayout(QHBoxLayout())
        top_buttons.layout().addWidget(btn_load_imzml)
        top_buttons.layout().addWidget(self.btn_view_metadata)

        widget.layout().addWidget(top_buttons)
        self.label_dataset = QLabel("No dataset loaded")
        self.label_dataset.setStyleSheet("color: #555;")
        self.label_dataset.setWordWrap(True)
        widget.layout().addWidget(self.label_dataset)
        widget.layout().addWidget(self.btn_maximize_preprocessing)
        widget.layout().setAlignment(
            self.btn_maximize_preprocessing, Qt.AlignmentFlag.AlignRight
        )
        self.btn_maximize_preprocessing.hide()

        widget.layout().addWidget(self.groupbox_preprocessing)

        # Scrollarea allows content to be larger than assigned space (small monitor)
        scroll_area = QScrollArea()
        scroll_area.setWidget(widget)
        self.setMinimumSize(400, 500)
        scroll_area.setWidgetResizable(True)

        self.setLayout(QVBoxLayout())
        self.layout().addWidget(scroll_area)

        ### Create & float selection widget
        self.selection_window = SelectionWindow(self)
        self.selection_window.show()

    # opens metadata window
    def open_metadata(self):
        """
        Opens a [MetadataWindow]
        """
        if not hasattr(self, "ms_object"):
            return
        self.metadata_window = MetadataWindow(self.ms_object, self)
        self.metadata_window.show()

    # opens imzml file
    def _run_background(self, func, on_done, on_error, label):
        """Run func() in a worker thread; the window stays responsive.

        on_done(result) / on_error(exception) run in the GUI thread.
        """
        from napari.qt.threading import thread_worker

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.btn_load_imzml.setEnabled(False)
        self.btn_load_imzml.setText(label)
        self.btn_execute_preprocessing.setEnabled(False)

        def finish():
            QApplication.restoreOverrideCursor()
            self.btn_load_imzml.setText("Load imzML")
            self.btn_load_imzml.setEnabled(True)
            self.btn_execute_preprocessing.setEnabled(
                getattr(self, "ms_object", None) is not None)

        def done(result):
            finish()
            on_done(result)

        def failed(exc):
            finish()
            on_error(exc)

        worker = thread_worker(func, ignore_errors=True)()
        worker.returned.connect(done)
        worker.errored.connect(failed)
        self._worker = worker          # keep a reference while it runs
        worker.start()

    def _open_file(self):
        """
        Opens dialog for user to choose a file, passes data to selection_window
        (the file is read in a background thread)
        """
        filepath = open_dialog(self, "*.imzML *.imzml")
        file_reader = napari_get_reader(filepath)
        if file_reader is None:
            return
        known = self.registry.find_path(filepath)
        if known is not None:
            QMessageBox.information(
                self, "Already loaded",
                f"This file is already loaded as '{known.tag}'; it is now "
                "the active dataset.")
            self.set_active_dataset(known.tag)
            return

        def work():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return file_reader(filepath)

        self._run_background(
            work, lambda ms: self._file_loaded(ms, filepath),
            self._file_load_failed, "Loading ...")

    def _file_load_failed(self, exc):
        if isinstance(exc, TypeError):
            return
        msg = QMessageBox()
        msg.setWindowTitle("Error")
        if isinstance(exc, UnboundLocalError):
            msg.setText(".ibd file not found in same directory")
        else:
            msg.setText(f"The file could not be loaded: {exc}")
        msg.exec()

    def _file_loaded(self, ms_object, filepath=""):
        self.ms_object = ms_object
        # the new dataset joins the others (they stay loaded) and becomes
        # the active one
        self._loading = self.registry.add(ms_object, filepath or "")

        # check if data is in centroid mode
        if not self.ms_object.check_centroid():
            msg = QMessageBox()
            msg.setWindowTitle("Profile detected")
            msg.setText("It appears the data is stored in profile mode. " + \
            "Do you want to convert it to centroid mode now?")
            msg.addButton(QMessageBox.StandardButton.Yes)
            msg.addButton(QMessageBox.StandardButton.No)
            if msg.exec() == QMessageBox.StandardButton.Yes:
                self._run_background(
                    self.ms_object.centroid_data,
                    lambda _: self._finish_load(),
                    self._centroid_failed, "Centroiding ...")
                return
        self._finish_load()

    def _centre_spectrum(self, ms):
        """(index, x, y, spectrum) of the acquired pixel nearest the centre"""
        x = int(ms.get_metadata()["max count x"] / 2)
        y = int(ms.get_metadata()["max count y"] / 2)
        # the centre pixel may lie outside irregularly shaped tissue:
        # use the acquired pixel nearest to it
        index = nearest_pixel(ms.coordinates, x, y)
        x, y = ms.coordinates[index][:2]
        return index, x, y, ms.get_spectrum(index)

    def _centroid_failed(self, exc):
        loading = getattr(self, "_loading", None)
        if loading is not None and loading.tag in self.registry:
            self.registry.remove(loading.tag)
            self._after_dataset_removed()
        self._file_load_failed(exc)

    def _update_dataset_label(self):
        ds = self.registry.active
        if ds is None:
            self.label_dataset.setText("No dataset loaded")
            self.label_dataset.setToolTip("")
            return
        n = len(self.registry)
        self.label_dataset.setText(
            f"Active dataset: {ds.tag}  ({ds.name})"
            + (f"  \u2013  {n} loaded" if n > 1 else ""))
        self.label_dataset.setToolTip(f"{ds.path}\n{ds.n_spectra} spectra")

    def _hide_layers_of_other_datasets(self, tag):
        """Images of other datasets sit in the same coordinate frame; hide
        them (not remove) so the new dataset is readable."""
        for layer in list(self.viewer.layers):
            other = layer_dataset(layer)
            if other is not None and other != tag:
                layer.visible = False

    def set_active_dataset(self, tag):
        """Make a loaded dataset the one the windows act on."""
        ds = self.registry.set_active(tag)
        self.ms_object = ds.ms
        index, x, y, spectrum = self._centre_spectrum(ds.ms)
        sw = self.selection_window
        sw.set_data(ds.ms, spectrum)
        what = (f"Normalized ({ds.ms.norm_type})" if ds.ms.is_norm
                else "Original")
        sw.plot_spectrum(title=f"{what} {(x, y)}, #{index}")
        sw.on_dataset_activated()
        self._update_dataset_label()
        self.btn_view_metadata.setEnabled(True)
        self.btn_execute_preprocessing.setEnabled(True)

    def _after_dataset_removed(self):
        if self.registry.active is not None:
            self.set_active_dataset(self.registry.active_tag)
            return
        self.ms_object = None
        self.selection_window.reset()
        self.selection_window.on_dataset_activated()
        self._update_dataset_label()
        self.btn_view_metadata.setEnabled(False)
        self.btn_execute_preprocessing.setEnabled(False)

    def rename_dataset(self, old, new):
        """Change a tag everywhere (layer names, layer metadata, labels).
        Raises ValueError for an invalid or used tag."""
        from ._datasets import retag

        self.registry.rename(old, new)
        new = new.strip()
        for layer in self.viewer.layers:
            if layer_dataset(layer) == old:
                layer.metadata["dataset"] = new
                layer.name = retag(layer.name, old, new)
        self.selection_window.refresh_dataset_ui()
        self._update_dataset_label()

    def close_dataset(self, tag):
        """Remove a dataset, its image layers and free its memory."""
        for layer in [l for l in self.viewer.layers
                      if layer_dataset(l) == tag]:
            self.viewer.layers.remove(layer)
        self.registry.remove(tag)
        self._after_dataset_removed()

    def _finish_load(self):
        # Take spectrum from the center as a default spectrum
        index, x, y, spectrum = self._centre_spectrum(self.ms_object)
        title = f"Original {(x,y)}, #{index}"
        self._hide_layers_of_other_datasets(self.registry.active_tag)
        self.selection_window.set_data(self.ms_object, spectrum)
        self.selection_window.refresh_dataset_ui()
        self.selection_window.plot_spectrum(title=title)
        try:
            self.selection_window.display_image_from_plot()
        except RuntimeError:
            msg = QMessageBox()
            msg.setWindowTitle("Metadata Error")
            msg.setText(
                "Metadata is incorrect. Please make sure the max count x and y are correct."
            )
            msg.exec()
            self.registry.remove(self.registry.active_tag)
            self._after_dataset_removed()
            return
        self._update_dataset_label()

        # enable buttons after loading data
        self.btn_view_metadata.setEnabled(True)
        self.btn_execute_preprocessing.setEnabled(True)
        self.selection_window.btn_reset_view.setEnabled(True)
        self.selection_window.btn_display_current_view.setEnabled(True)
        self.selection_window.btn_select_roi.setEnabled(True)
        self.selection_window.btn_true_mean_spectrum.setEnabled(True)
        self.selection_window.btn_export_spectrum_data.setEnabled(True)
        self.selection_window.btn_export_spectrum_plot.setEnabled(True)
        self.btn_execute_preprocessing.setEnabled(True)

    def preprocess(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.ms_object.reset_preprocessing()
        if self.checkbox_noise_reduction.isChecked():
            try:
                filter_limit = float(self.lineedit_noise_reduction.text())
            except ValueError:
                msg = QMessageBox()
                msg.setWindowTitle("Error")
                msg.setText("Noise reduction value is not a number")
                QApplication.restoreOverrideCursor()
                msg.exec()
                return
            if filter_limit < 0 or filter_limit > 100:
                msg = QMessageBox()
                msg.setWindowTitle("Error")
                msg.setText("Noise reduction value must be between 0 and 100")
                QApplication.restoreOverrideCursor()
                msg.exec()
                return
            self.ms_object.noise_reduction(filter_limit)
        normalization_method = self.combobox_scale.currentText()
        if self.lineedit_reference.text() != "":
            mz = float(self.lineedit_reference.text())
            self.ms_object.normalize(normalization_method, mz)
        else:
            self.ms_object.normalize(normalization_method)
        if self.checkbox_hotspot_removal.isChecked():
            try:
                filter_limit = float(self.lineedit_hotspot_removal.text())
            except ValueError:
                msg = QMessageBox()
                msg.setWindowTitle("Error")
                msg.setText("Hotspot removal value is not a number")
                QApplication.restoreOverrideCursor()
                msg.exec()
                return
            if filter_limit < 0 or filter_limit > 100:
                msg = QMessageBox()
                msg.setWindowTitle("Error")
                msg.setText("Hotspot removal value must be between 0 and 100")
                QApplication.restoreOverrideCursor()
                msg.exec()
                return
            self.ms_object.remove_hotspots(filter_limit)
        QApplication.restoreOverrideCursor()

    def _hide_preprocessing(self):
        """
        Hides preprocessing steps
        """
        self.btn_maximize_preprocessing.show()
        self.groupbox_preprocessing.hide()

    def _show_preprocessing(self):
        """
        Shows preprocessing steps
        """
        self.groupbox_preprocessing.show()
        self.btn_maximize_preprocessing.hide()

    def toggle_reference_selection(self, metric):
        if metric == "peak":
            self.label_reference.show()
            self.lineedit_reference.show()
        else:
            self.label_reference.hide()
            self.lineedit_reference.hide()
