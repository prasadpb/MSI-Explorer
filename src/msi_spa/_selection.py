import csv
import os
import math
import re
import cv2
from qtpy.QtCore import Qt
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QComboBox,
    QLineEdit,
    QSizePolicy,
    QGridLayout,
    QFrame,
    QScrollArea,
    QSplitter,
    QMessageBox,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.widgets import SpanSelector
import numpy as np
import napari
from PIL import ImageFont, ImageDraw, Image

from ._database import DatabaseWindow
from ._datasets import DatasetRegistry, layer_dataset, layer_name
from ._datasets_window import DatasetsWindow
from ._style import ACCENT, STYLE, WINDOW_TITLE
from ._compare_window import CompareWindow
from ._adducts import NEGATIVE, POSITIVE, mz_from_neutral
from ._chat_window import ChatWindow
from ._online_window import OnlineSearchWindow
from ._patterns_window import PatternsWindow
from ._registration_window import RegistrationWindow
from ._segmentation_window import SegmentationWindow
from ._targeted_window import TargetedWindow
from ._plot_utils import (
    SYNC_WINDOW,
    in_range,
    layer_mz,
    ppm_to_da,
    y_limits,
    zoom_limits,
    zoom_window,
)

INK = "#4a5260"


def _card(title):
    """A white rounded section with a small upper-case heading."""
    frame = QFrame()
    frame.setObjectName("msi_card")
    box = QVBoxLayout(frame)
    box.setContentsMargins(12, 8, 12, 10)
    box.setSpacing(6)
    head = QLabel(title.upper())
    head.setProperty("role", "section")
    box.addWidget(head)
    return frame, box


def _row(*items, stretch_after=None):
    row = QHBoxLayout()
    row.setSpacing(8)
    for it in items:
        if it == "stretch":
            row.addStretch(1)
        else:
            row.addWidget(it)
    return row


from ._true_mean_spec import get_true_mean_spec
from ._writer import save_dialog
from ._spectre_du_roi import spectre_du_roi


class SelectionWindow(QWidget):
    """
    A (QWidget) window to handle selection of m/z values

    Attributes
    ----------
    viewer : Viewer
        The Napari viewer instance
    metabolites : dict
        Holds all information about m/z, (name, description)
    label_mz_annotation : QLabel
        Displays description of m/z
    radio_btn_replace_layer : QRadioButton
        Determines if main image layer is replaced or new one is created
    lineedit_mz_range : QLineEdit
        Tolerance in calculating image from m/z
    lineedit_mz_filter : QLineEdit
        Filter string for metabolites
    combobox_mz : QComboBox
        Holds all selectable m/z values
    database_window : QWidget
        The window to select databases to be used
    ms_object : Maldi_MS
        Maldi_MS object holding the metadata
    data_array : array
        array holding X and Y coordinates of the current spectrum
    displayed_data : array
        array holding X and Y coordinates of the currently displayed part of the current spectrum
    sample_mean_spectrum : tuple
        tuple holding numpy arrays with X and Y coordinates of the mean spectrum

    Methods
    -------
    keyPressEvent(event)
        gets spectrum at position of [event] and passes it to [update_plot]
    plot(data)
        Creates a canvas for a given spectrum
    update_plot(data)
        Replaces displayed canvas with new canvas
    reset_plot()
        Replaces canvas with fully zoomed out canvas
    select_database()
        Opens a [DatabaseWindow]
    display_image(mz, tolerance)
        Replaces/Adds new image layer with selected m/z & tolerance
    set_data()
        Set MSObject and the current spectrum data as attributes
    update_mzs()
        Updates the m/z values displayed in the combobox to match those selected from the databases
    display_description()
        Adds the description of the metabolite to the label
    filter_mzs()
        Filters metabolites by text in lineedit_mz_filter
    display_image_from_plot()
        Displays image of the currently displayed m/z range in the plot
    sample_mean_spectrum()
        Displays the mean spectrum in the graph view
    """

    def __init__(self, parent):
        """
        Parameters
        ----------
        viewer : Viewer
            The Napari viewer instance
        """
        super().__init__()
        self.parent = parent
        self.viewer = parent.viewer
        self.setObjectName("msi_window")
        self.setWindowTitle(WINDOW_TITLE)
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(640)
        self.resize(980, 900)
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(14, 12, 14, 14)
        self.layout().setSpacing(10)
        self._switching = False

        # self.plot()
        self.canvas = self.initialize_plot()

        self.metabolites = {}
        self.modified_metabolites = {}

        ### QObjects

        # Labels
        label_mean = QLabel("Mean")
        label_mean.setMaximumWidth(80)
        label_select_database = QLabel("Select Database")
        label_select_database.setMaximumWidth(180)
        label_search = QLabel("Search")
        label_search.setMaximumWidth(80)
        label_mz = QLabel("Molecule")
        label_mz.setMaximumWidth(100)
        label_range = QLabel("Range")
        label_range.setMaximumWidth(80)
        label_mode = QLabel("Display Mode")
        label_mode.setMaximumWidth(160)
        label_charge = QLabel("Charge")
        label_charge.setMaximumWidth(80)
        label_adduct = QLabel("Adduct")
        label_adduct.setMaximumWidth(80)

        label_target = QLabel("Target m/z")
        label_target.setMaximumWidth(100)
        label_plot_style = QLabel("Plot style")
        label_plot_style.setMaximumWidth(100)

        self.label_mz_annotation = QLabel("Annotation")
        self.label_mz_annotation.setMinimumWidth(200)
        self.label_mz_annotation.setMaximumWidth(600)

        # Buttons
        self.btn_reset_view = QPushButton("Reset")
        self.btn_reset_view.setMaximumWidth(80)
        self.btn_display_current_view = QPushButton("Show image")
        self.btn_display_current_view.setMaximumWidth(120)
        self.btn_export_spectrum_data = QPushButton("Export spectrum data")
        self.btn_export_spectrum_data.setMaximumWidth(180)
        self.btn_export_spectrum_plot = QPushButton("Export spectrum plot")
        self.btn_export_spectrum_plot.setMaximumWidth(180)
        btn_select_database = QPushButton("Select")
        btn_select_database.setMaximumWidth(80)
        btn_targeted = QPushButton("Extract targeted images")
        btn_targeted.setMaximumWidth(200)
        btn_targeted.setToolTip(
            "Ion images for all ions of the selected database(s) "
            "(top N by intensity), as a stack or layers"
        )
        btn_targeted.clicked.connect(self.open_targeted_window)
        btn_segmentation = QPushButton("Segmentation")
        btn_segmentation.setMaximumWidth(120)
        btn_segmentation.setToolTip(
            "Unsupervised segmentation: PCA + k-means, spatially-aware "
            "hierarchical (Ward) or NMF"
        )
        btn_segmentation.clicked.connect(self.open_segmentation_window)
        btn_patterns = QPushButton("Spatial patterns")
        btn_patterns.setMaximumWidth(130)
        btn_patterns.setToolTip(
            "Classify ion images by spatial pattern (hot-spot, gradient, "
            "peripheral, ...) and group co-localizing ions"
        )
        btn_patterns.clicked.connect(self.open_patterns_window)
        btn_registration = QPushButton("Registration")
        btn_registration.setMaximumWidth(110)
        btn_registration.setToolTip(
            "Register an optical image to the MSI grid with landmarks"
        )
        btn_registration.clicked.connect(self.open_registration_window)
        btn_online = QPushButton("Online search")
        btn_online.setMaximumWidth(110)
        btn_online.setToolTip(
            "Search PubChem, ChEBI, LIPID MAPS and a local HMDB/LMDB index "
            "for candidates of an m/z (putative annotations)"
        )
        btn_online.clicked.connect(self.open_online_window)
        btn_chat = QPushButton("Chat agent")
        btn_chat.setMaximumWidth(110)
        btn_chat.setToolTip(
            "Ask an assistant to run analyses (needs an API key and the "
            "optional 'anthropic' package; summaries only by default)"
        )
        btn_chat.clicked.connect(self.open_chat_window)
        self.label_selected_db = QLabel("none selected")
        self.label_selected_db.setMaximumWidth(260)
        self.selected_databases = []
        self.btn_select_roi = QPushButton("Select ROI for mean spectrum")
        self.btn_select_roi.setMaximumWidth(225)
        self.btn_roi_mean = QPushButton("Calculate mean spectrum for ROI")
        self.btn_roi_mean.setMaximumWidth(240)
        self.btn_true_mean_spectrum = QPushButton("Show true mean spectrum")
        self.btn_true_mean_spectrum.setMaximumWidth(200)

        self.btn_true_mean_spectrum.setToolTip(
            "Mean spectrum over all pixels (sum of intensities / number of "
            "pixels). WARNING: This may take a while the first time you run it!"
        )

        self.btn_reset_view.clicked.connect(self.reset_plot)
        self.btn_display_current_view.clicked.connect(
            self.display_image_from_plot
        )
        btn_select_database.clicked.connect(self.select_database)
        self.btn_select_roi.clicked.connect(self.select_roi)
        self.btn_roi_mean.clicked.connect(self.calculate_roi_mean_spectrum)
        self.btn_true_mean_spectrum.clicked.connect(
            self.calculate_true_mean_spectrum
        )
        self.btn_export_spectrum_data.clicked.connect(
            self.export_spectrum_data
        )
        self.btn_export_spectrum_plot.clicked.connect(
            self.export_spectrum_plot
        )

        self.btn_reset_view.setEnabled(False)
        self.btn_display_current_view.setEnabled(False)
        self.btn_select_roi.setEnabled(False)
        self.btn_true_mean_spectrum.setEnabled(False)
        self.btn_export_spectrum_data.setEnabled(False)
        self.btn_export_spectrum_plot.setEnabled(False)

        self.btn_roi_mean.hide()

        # Radiobuttons
        self.radio_btn_replace_layer = QRadioButton("Single Panel_view")
        self.radio_btn_replace_layer.setMaximumWidth(180)
        radio_btn_add_layer = QRadioButton("Multi")
        radio_btn_add_layer.setMaximumWidth(80)
        radio_btn_add_layer.setChecked(True)  # Multi is the default

        # Lineedits
        self.lineedit_mz_range = QLineEdit("0.1")
        self.lineedit_mz_range.setMaximumWidth(100)
        self.lineedit_mz_filter = QLineEdit()
        self.lineedit_mz_filter.setMaximumWidth(400)
        self.lineedit_mz_filter.setPlaceholderText("Filter")

        self.lineedit_mz_filter.editingFinished.connect(self.filter_mzs)

        # Direct target m/z input (independent of the databases)
        self.lineedit_target_mz = QLineEdit()
        self.lineedit_target_mz.setMaximumWidth(120)
        self.lineedit_target_mz.setPlaceholderText("e.g. 140.0673")
        self.lineedit_target_mz.setValidator(QDoubleValidator(0.0, 1e6, 6))
        self.lineedit_target_mz.returnPressed.connect(self.display_target_mz)
        self.lineedit_target_tol = QLineEdit("0.1")
        self.lineedit_target_tol.setMaximumWidth(70)
        self.lineedit_target_tol.setValidator(QDoubleValidator(0.0, 1e6, 6))
        self.lineedit_target_tol.returnPressed.connect(self.display_target_mz)
        self.combobox_target_unit = QComboBox()
        self.combobox_target_unit.addItems(["Da", "ppm"])
        self.combobox_target_unit.setToolTip("Unit of the tolerance (+/-)")
        self.btn_target_show = QPushButton("Show")
        self.btn_target_show.setMaximumWidth(70)
        self.btn_target_show.clicked.connect(self.display_target_mz)

        # Spectrum drawing style
        self.combobox_plot_style = QComboBox()
        self.combobox_plot_style.addItems(["Auto", "Line", "Stems"])
        self.combobox_plot_style.setToolTip(
            "Auto: follows the spectrum type declared in the imzML file"
        )
        self.combobox_plot_style.currentTextChanged.connect(
            lambda _: self.reset_plot()
            if hasattr(self, "current_spectrum")
            else None
        )

        # Comboboxes
        self.combobox_mz = QComboBox()
        self.combobox_mz.setMinimumWidth(100)
        self.combobox_mz.setMaximumWidth(200)
        self.combobox_mz.setInsertPolicy(QComboBox.InsertAlphabetically)
        self.combobox_adduct = QComboBox()
        self.combobox_adduct.setInsertPolicy(QComboBox.InsertAlphabetically)
        self.combobox_charge = QComboBox()
        self.combobox_charge.setInsertPolicy(QComboBox.InsertAlphabetically)
        self.combobox_charge.addItems(["neutral", "positive", "negative"])

        self.combobox_mz.currentTextChanged.connect(self.display_image)
        self.combobox_mz.currentTextChanged.connect(self.display_description)
        self.combobox_charge.currentTextChanged.connect(self.update_adducts)
        self.update_adducts()
        self.combobox_adduct.currentTextChanged.connect(self.update_mzs)

        ### Organize objects: header + cards

        for label in (label_mean, label_select_database, label_search,
                      label_mz, label_range, label_mode, label_charge,
                      label_adduct, label_target, label_plot_style):
            label.setMaximumWidth(16777215)
        self.label_mz_annotation.setMinimumWidth(0)
        self.label_mz_annotation.setMaximumWidth(16777215)
        self.label_mz_annotation.setWordWrap(True)
        self.label_mz_annotation.setProperty("role", "hint")
        self.label_selected_db.setMaximumWidth(16777215)
        self.label_selected_db.setProperty("role", "hint")
        self.lineedit_mz_filter.setMaximumWidth(16777215)
        self.lineedit_mz_range.setMaximumWidth(90)
        self.lineedit_target_mz.setMaximumWidth(130)
        self.lineedit_target_tol.setMaximumWidth(80)
        for b in (btn_targeted, btn_select_database, btn_segmentation,
                  btn_patterns, btn_registration, btn_online, btn_chat,
                  self.btn_reset_view, self.btn_display_current_view,
                  self.btn_export_spectrum_data,
                  self.btn_export_spectrum_plot, self.btn_select_roi,
                  self.btn_roi_mean, self.btn_true_mean_spectrum,
                  self.btn_target_show):
            b.setMaximumWidth(16777215)
        for b in (self.btn_display_current_view, btn_targeted,
                  self.btn_target_show):
            b.setProperty("accent", True)

        title = QLabel(WINDOW_TITLE)
        title.setObjectName("msi_title")
        subtitle = QLabel("Spectrum explorer")
        subtitle.setObjectName("msi_subtitle")
        self.combo_dataset = QComboBox()
        self.combo_dataset.setMinimumWidth(90)
        self.combo_dataset.activated.connect(self._combo_changed)
        self.label_active_ds = QLabel("no dataset loaded")
        self.label_active_ds.setProperty("role", "hint")
        btn_datasets = QPushButton("Datasets\u2026")
        btn_datasets.setToolTip("List loaded datasets, rename their tags, "
                                "close them")
        btn_datasets.clicked.connect(self.open_datasets_window)
        self.btn_compare = QPushButton("Compare\u2026")
        self.btn_compare.setToolTip(
            "Show the same ions of several datasets side by side, with "
            "shared contrast and a statistics table")
        self.btn_compare.clicked.connect(self.open_compare_window)
        # heading with the window's role on a second row below it
        heading = QWidget()
        heading_box = QVBoxLayout(heading)
        heading_box.setContentsMargins(0, 0, 0, 0)
        heading_box.setSpacing(0)
        heading_box.addWidget(title)
        heading_box.addWidget(subtitle)
        self.layout().addLayout(_row(
            heading, "stretch", QLabel("Dataset"),
            self.combo_dataset, self.label_active_ds, btn_datasets,
            self.btn_compare))
        self.refresh_dataset_ui()

        # spectrum card
        spec_card, spec_box = _card("Spectrum")
        self.canvas.setMinimumHeight(240)
        spec_box.addWidget(self.canvas, 1)
        spec_box.addLayout(_row(
            self.btn_display_current_view, self.btn_reset_view, "stretch",
            self.btn_export_spectrum_data, self.btn_export_spectrum_plot))
        # everything below the plot sits in a scrollable panel under a
        # draggable splitter, so the plot can be made as large as needed
        controls = QWidget()
        controls.setObjectName("msi_controls")
        ctl = QVBoxLayout(controls)
        ctl.setContentsMargins(0, 0, 6, 0)
        ctl.setSpacing(10)

        # target m/z card
        target_card, target_box = _card("Target m/z")
        target_box.addLayout(_row(
            self.lineedit_target_mz, QLabel("\u00b1"),
            self.lineedit_target_tol, self.combobox_target_unit,
            self.btn_target_show, "stretch", label_plot_style,
            self.combobox_plot_style))
        ctl.addWidget(target_card)

        # mean spectrum card
        mean_card, mean_box = _card("Mean spectrum")
        mean_box.addLayout(_row(
            self.btn_true_mean_spectrum, self.btn_select_roi,
            self.btn_roi_mean, "stretch"))
        ctl.addWidget(mean_card)

        # databases and analysis card (two rows: nothing is truncated)
        tools_card, tools_box = _card("Databases and analysis")
        tools_box.addLayout(_row(
            btn_select_database, self.label_selected_db, "stretch",
            btn_targeted))
        tools_box.addLayout(_row(
            btn_segmentation, btn_patterns, btn_registration, btn_online,
            btn_chat, "stretch"))
        ctl.addWidget(tools_card)

        # annotation search card
        search_card, search_box = _card("Annotation search")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.addWidget(label_search, 0, 0)
        grid.addWidget(self.lineedit_mz_filter, 0, 1)
        grid.addWidget(label_charge, 0, 2)
        grid.addWidget(self.combobox_charge, 0, 3)
        grid.addWidget(label_adduct, 0, 4)
        grid.addWidget(self.combobox_adduct, 0, 5)
        grid.addWidget(label_mz, 1, 0)
        grid.addWidget(self.combobox_mz, 1, 1)
        grid.addWidget(label_range, 1, 2)
        grid.addWidget(self.lineedit_mz_range, 1, 3)
        grid.addWidget(self.label_mz_annotation, 1, 4, 1, 2)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(5, 1)
        search_box.addLayout(grid)
        ctl.addWidget(search_card)

        # display mode
        ctl.addLayout(_row(
            label_mode, self.radio_btn_replace_layer, radio_btn_add_layer,
            "stretch"))
        ctl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(controls)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.addWidget(spec_card)
        self.splitter.addWidget(scroll)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setCollapsible(0, False)
        self.splitter.setSizes([520, 360])
        self.layout().addWidget(self.splitter, 1)

        # image layers <-> spectrum synchronisation
        self._marker_mzs = []
        self._marker_lines = []
        self._note_artist = None
        self._suppress_zoom = False
        self._connect_viewer_events()

        @self.viewer.bind_key("s")
        def read_cursor_position(viewer):
            """
            Gets index of spectrum at cursor position,
            gets spectrum at index,
            passes spectrum to [update_plot]

            Parameters
            ----------
            viewer : Viewer
                The Napari viewer instance
            """
            position = viewer.cursor.position
            # Add +1 due to data coordinates starting at (1,1)
            x = int(round(position[-1]) / self.SCALE_FACTOR) + 1
            y = int(round(position[-2]) / self.SCALE_FACTOR) + 1
            print(f"position: {position}, x: {x}, y: {y}")
            index = self.ms_object.get_index(y, x)
            if index == -1:
                return
            normalized = f"Normalized ({self.ms_object.norm_type})"
            title = f"{normalized if self.ms_object.is_norm else 'Original'} {(y, x)}, #{index}"
            spectrum = self.ms_object.get_spectrum(index)
            self.current_spectrum = np.asarray(spectrum)
            self.plot_spectrum(title=title)

    # ---- datasets ----------------------------------------------------
    @property
    def registry(self):
        reg = getattr(self.parent, "registry", None)
        return reg if isinstance(reg, DatasetRegistry) else None

    @property
    def active_dataset(self):
        reg = self.registry
        return reg.active if reg is not None else None

    @property
    def dataset_tag(self):
        ds = self.active_dataset
        return ds.tag if ds is not None else None

    @property
    def SCALE_FACTOR(self):
        """display upscaling of the active dataset's layers"""
        ds = self.active_dataset
        if ds is not None:
            return ds.scale_factor
        return self.__dict__.get("_scale_factor")

    @SCALE_FACTOR.setter
    def SCALE_FACTOR(self, value):
        ds = self.active_dataset
        if ds is not None:
            ds.scale_factor = value
        self.__dict__["_scale_factor"] = value

    @property
    def mean_spectra(self):
        ds = self.active_dataset
        if ds is not None:
            return ds.mean_spectra
        return self.__dict__.setdefault("_mean_spectra", {})

    def _in_active_dataset(self, layer):
        """True for layers of the active dataset (and untagged layers)"""
        tag = layer_dataset(getattr(layer, "metadata", None))
        return tag is None or tag == self.dataset_tag

    def refresh_dataset_ui(self):
        """Dataset selector and the name of the active dataset"""
        reg = self.registry
        self.combo_dataset.blockSignals(True)
        self.combo_dataset.clear()
        if reg is not None:
            for ds in reg:
                self.combo_dataset.addItem(ds.tag, ds.tag)
                self.combo_dataset.setItemData(
                    self.combo_dataset.count() - 1,
                    f"{ds.name}\n{ds.path}", Qt.ItemDataRole.ToolTipRole)
            if reg.active is not None:
                self.combo_dataset.setCurrentIndex(
                    reg.tags.index(reg.active_tag))
        self.combo_dataset.blockSignals(False)
        ds = self.active_dataset
        if ds is None:
            self.label_active_ds.setText("no dataset loaded")
            self.label_active_ds.setToolTip("")
        else:
            name = ds.name if len(ds.name) <= 34 else ds.name[:33] + "\u2026"
            self.label_active_ds.setText(name)
            self.label_active_ds.setToolTip(f"{ds.name}\n{ds.path}\n"
                                            f"{ds.n_spectra} spectra")
        self.combo_dataset.setToolTip(
            "Active dataset: the spectrum window, the analysis windows and "
            "the chat agent act on it. Selecting one of its image layers "
            "in napari activates it too.")

    def on_dataset_activated(self):
        """After the active dataset changed: windows opened for the previous
        one are closed (they would act on the wrong data)."""
        for name in ("targeted_window", "mass_error_window", "segmentation_window",
                     "patterns_window", "registration_window",
                     "online_window"):
            win = getattr(self, name, None)
            if win is not None and win.isVisible():
                win.close()
        self._marker_mzs = []
        self.refresh_dataset_ui()

    def _combo_changed(self, index):
        tag = self.combo_dataset.itemData(index)
        if tag and hasattr(self.parent, "set_active_dataset"):
            self.parent.set_active_dataset(tag)

    def _follow_layer_dataset(self, layer):
        """A layer of another dataset was selected: make that dataset
        active (spectrum, double-click and analyses then match the image)."""
        tag = layer_dataset(getattr(layer, "metadata", None))
        reg = self.registry
        if (tag and reg is not None and tag in reg and tag != reg.active_tag
                and not self._switching
                and hasattr(self.parent, "set_active_dataset")):
            self._switching = True
            try:
                self.parent.set_active_dataset(tag)
            finally:
                self._switching = False

    def _tag_title(self, window):
        """Window title ends with the dataset the window works on"""
        tag = self.dataset_tag
        if tag and self.registry is not None and len(self.registry) > 1:
            window.setWindowTitle(f"{window.windowTitle()} [{tag}]")

    def open_datasets_window(self):
        self.datasets_window = DatasetsWindow(self)
        self.datasets_window.show()
        self.datasets_window.raise_()

    def open_compare_window(self):
        reg = self.registry
        if reg is None or len(reg) < 2:
            QMessageBox.information(
                self, "Compare datasets",
                "Load at least two datasets first (Load imzML in the main "
                "panel, once per file).")
            return
        self.compare_window = CompareWindow(self)
        self.compare_window.show()
        self.compare_window.raise_()

    def keyPressEvent(self, event):
        """
        Gets index of spectrum at event position,
        gets spectrum at index,
        passes spectrum to [update_plot]

        Parameters
        ----------
        event : Event
            The Event calling this function
        """
        if event.text() == "s":
            position = self.viewer.cursor.position
            # Add +1 due to data coordinates starting at (1,1)
            x = int(round(position[-1]) / self.SCALE_FACTOR) + 1
            y = int(round(position[-2]) / self.SCALE_FACTOR) + 1
            print(f"x: {x}, y: {y}")
            index = self.ms_object.get_index(y, x)
            if index == -1:
                return
            normalized = f"Normalized ({self.ms_object.norm_type})"
            title = f"{normalized if self.ms_object.is_norm else 'Original:'} {(y, x)}, #{index}"
            spectrum = self.ms_object.get_spectrum(index)
            self.current_spectrum = np.asarray(spectrum)
            self.plot_spectrum(title=title)

    def initialize_plot(self):
        figure = Figure(figsize=(7, 4), dpi=100, constrained_layout=True)
        axes = figure.add_subplot(111)
        self.axes = axes
        self._style_axes()
        canvas = FigureCanvas(figure)

        def onselect(min, max):
            if not hasattr(self, "current_spectrum"):
                return
            low, high = self.axes.get_xlim()
            if max - min < (high - low) * 0.01:
                return  # a click or double-click, not a drag
            min_bound_data = self.current_spectrum[
                :, self.current_spectrum[0, :] >= min
            ]
            selected_data = min_bound_data[:, min_bound_data[0, :] <= max]
            self.plot_spectrum(selected_data)

        self.selector = SpanSelector(
            axes, onselect=onselect, direction="horizontal"
        )
        canvas.mpl_connect("scroll_event", self.on_scroll)
        canvas.mpl_connect("button_press_event", self.on_plot_click)
        return canvas

    def _style_axes(self, title=None):
        """Clean look: light grid, no top/right frame, left-aligned title."""
        ax = self.axes
        ax.figure.set_facecolor("white")
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9aa3b0")
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(True, axis="y", color="#e6e9ef", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("m/z", color=INK, fontsize=10)
        ax.set_ylabel("intensity", color=INK, fontsize=10)
        if title:
            ax.set_title(title, loc="left", fontsize=10, color="#2b2f36")

    def on_scroll(self, event):
        """Mouse wheel zooms the m/z axis around the cursor."""
        if (
            not hasattr(self, "current_spectrum")
            or event.inaxes is not self.axes
            or event.xdata is None
        ):
            return
        mz, intensities = self.current_spectrum[0], self.current_spectrum[1]
        factor = 1 / 1.25 if event.button == "up" else 1.25
        xlim = zoom_limits(
            self.axes.get_xlim(),
            event.xdata,
            factor,
            (float(mz.min()), float(mz.max())),
        )
        self.axes.set_xlim(xlim)
        mask = (mz >= xlim[0]) & (mz <= xlim[1])
        if np.any(mask):
            self.axes.set_ylim(*y_limits(intensities[mask]))
        self.canvas.draw_idle()

    def on_plot_click(self, event):
        """Double-click on the spectrum shows the ion image at that m/z."""
        if (
            not event.dblclick
            or event.button != 1
            or event.inaxes is not self.axes
            or event.xdata is None
            or not hasattr(self, "ms_object")
        ):
            return
        self._suppress_zoom = True  # the user is already looking at this m/z
        try:
            self.display_image(event.xdata)
        finally:
            self._suppress_zoom = False

    # ---- image layers <-> spectrum synchronisation --------------------
    def _connect_viewer_events(self):
        selection = self.viewer.layers.selection
        selection.events.active.connect(self._on_active_layer)
        selection.events.changed.connect(self._on_selection_changed)
        self.viewer.layers.events.removed.connect(self._on_selection_changed)
        self.viewer.dims.events.current_step.connect(self._on_step_changed)

    def _current_step(self):
        try:
            return int(self.viewer.dims.current_step[0])
        except (IndexError, TypeError, ValueError):
            return 0

    def _active_mz(self):
        """m/z of the active layer (None if it is not an ion image)"""
        active = self.viewer.layers.selection.active
        if active is None or not self._in_active_dataset(active):
            return None
        return layer_mz(getattr(active, "metadata", None), self._current_step())

    def _selected_mzs(self):
        """m/z of all selected ion-image layers, active layer first"""
        step = self._current_step()
        selection = self.viewer.layers.selection
        active = selection.active
        layers = list(selection)
        ordered = ([active] if active is not None and active in layers else [])
        ordered += [layer for layer in layers if layer is not active]
        mzs = []
        for layer in ordered:
            if not self._in_active_dataset(layer):
                continue
            mz = layer_mz(getattr(layer, "metadata", None), step)
            if mz is not None and mz not in mzs:
                mzs.append(mz)
        return mzs

    def _has_spectrum(self):
        return (
            getattr(self, "current_spectrum", None) is not None
            and hasattr(self, "ms_object")
            and self.ms_object is not None
        )

    def _acquired_range(self):
        """(low, high) m/z acquired in the whole dataset"""
        rng = getattr(getattr(self, "ms_object", None), "mz_range", None)
        if rng is None and getattr(self, "current_spectrum", None) is not None:
            spectrum = np.asarray(self.current_spectrum)
            rng = (float(spectrum[0].min()), float(spectrum[0].max()))
        return rng

    def _draw_markers(self):
        """
        Dotted red line at the m/z of each selected ion image, and a short
        note when an m/z is outside the acquired range or has no signal in
        the spectrum shown
        """
        for artist in self._marker_lines + [getattr(self, "_note_artist", None)]:
            if artist is None:
                continue
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self._note_artist = None
        rng = self._acquired_range()
        inside = [mz for mz in self._marker_mzs if in_range(mz, rng)]
        outside = [mz for mz in self._marker_mzs if not in_range(mz, rng)]
        self._marker_lines = [
            self.axes.axvline(
                mz, color="red", linewidth=1.2, linestyle=":", alpha=0.95
            )
            for mz in inside
        ]
        notes = [
            f"m/z {mz:.4f} is outside the acquired range "
            f"{rng[0]:.1f}-{rng[1]:.1f}"
            for mz in outside[:3]
        ]
        if len(outside) > 3:
            notes.append(f"... and {len(outside) - 3} more outside the range")
        spectrum = getattr(self, "current_spectrum", None)
        if spectrum is not None:
            data = np.asarray(spectrum)
            half = SYNC_WINDOW / 2
            for mz in inside[:3]:
                near = (data[0] >= mz - half) & (data[0] <= mz + half)
                if not np.any(data[1][near] > 0):
                    notes.append(
                        f"no signal in this spectrum near m/z {mz:.4f}"
                    )
        if notes:
            self._note_artist = self.axes.text(
                0.01, 0.99, "\n".join(notes), transform=self.axes.transAxes,
                va="top", ha="left", fontsize=8, color="dimgray",
            )
        self.canvas.draw_idle()

    def sync_markers(self):
        self._marker_mzs = self._selected_mzs() if self._has_spectrum() else []
        self._draw_markers()

    def zoom_to(self, mz):
        """Show a SYNC_WINDOW wide m/z window centred on mz"""
        spectrum = np.asarray(self.current_spectrum)
        low, high = zoom_window(mz, SYNC_WINDOW, self._acquired_range())
        self.axes.set_xlim(low, high)
        mask = (spectrum[0] >= low) & (spectrum[0] <= high)
        values = spectrum[1][mask] if np.any(mask) else spectrum[1]
        self.axes.set_ylim(*y_limits(values))
        self.canvas.draw_idle()

    def _on_active_layer(self, event=None):
        """Clicking an ion image layer: zoom to its m/z and mark it"""
        try:
            self._follow_layer_dataset(
                self.viewer.layers.selection.active)
            self.sync_markers()
            mz = self._active_mz()
            if (
                mz is not None
                and self._has_spectrum()
                and not self._suppress_zoom
                and in_range(mz, self._acquired_range())
            ):
                self.zoom_to(mz)
        except Exception as error:  # never break the napari event loop
            print(f"spectrum sync failed: {error}")

    def _on_selection_changed(self, event=None):
        try:
            self.sync_markers()
        except Exception as error:
            print(f"spectrum sync failed: {error}")

    def _on_step_changed(self, event=None):
        """Slider of a targeted-ion stack moved: follow with the marker"""
        try:
            self.sync_markers()
            mz = self._active_mz()
            if (
                mz is not None
                and self._has_spectrum()
                and in_range(mz, self._acquired_range())
            ):
                low, high = self.axes.get_xlim()
                if not low <= mz <= high:
                    self.zoom_to(mz)
        except Exception as error:
            print(f"spectrum sync failed: {error}")

    def display_target_mz(self):
        """Show the ion image for the typed target m/z and tolerance."""
        if not hasattr(self, "ms_object"):
            return
        try:
            mz = float(self.lineedit_target_mz.text().replace(",", "."))
            tol = float(self.lineedit_target_tol.text().replace(",", "."))
        except ValueError:
            return
        if self.combobox_target_unit.currentText() == "ppm":
            tol = ppm_to_da(mz, tol)
        self.display_image(mz, tol)

    def plot_spectrum(self, spectrum=None, title=None):
        if title is None:
            title = self.axes.get_title(loc="left")
        reg, tag = self.registry, self.dataset_tag
        if title and tag and reg is not None and len(reg) > 1:
            title = f"[{tag}] " + re.sub(r"^\[[^\]]*\]\s*", "", title)
        self.axes.clear()
        if spectrum is None:
            spectrum = self.current_spectrum
        style = self.combobox_plot_style.currentText()
        if style == "Auto":
            style = "Stems" if self.ms_object.check_centroid() else "Line"
        self._marker_lines = []  # removed together with the cleared axes
        self._note_artist = None
        if style == "Stems":
            self.axes.stem(*spectrum, markerfmt=" ", basefmt=" ",
                           linefmt=ACCENT)
        else:
            self.axes.plot(*spectrum, linewidth=0.9, color=ACCENT)
        self.axes.set_ylim(*y_limits(spectrum[1]))
        self.axes.ticklabel_format(useOffset=False)
        self._style_axes(title)
        self._draw_markers()
        self.canvas.draw()

    def reset_plot(self):
        """
        Replaces canvas with fully zoomed out canvas
        """
        self.plot_spectrum(self.current_spectrum)

    def get_plot_limits(self):
        xmargin, _ = self.axes.margins()
        low, high = self.axes.get_xlim()
        interval = (high - low) / (1 + xmargin * 2)
        data_low = (high - low - interval) / 2 + low
        data_high = data_low + interval
        return data_low, data_high

    def update_database_label(self):
        """Shows the names of the selected databases next to the button"""
        names = ", ".join(self.selected_databases)
        if not names:
            self.label_selected_db.setText("none selected")
            self.label_selected_db.setToolTip("")
            return
        short = names if len(names) <= 36 else names[:35] + "\u2026"
        self.label_selected_db.setText(short)
        self.label_selected_db.setToolTip(names)

    def open_targeted_window(self):
        """
        Opens a [TargetedWindow] for the currently selected database ions
        """
        if not hasattr(self, "ms_object") or not self.modified_metabolites:
            print("Load data and select a database first")
            return
        self.targeted_window = TargetedWindow(self)
        self._tag_title(self.targeted_window)
        self.targeted_window.show()

    def open_segmentation_window(self):
        """
        Opens a [SegmentationWindow] for the loaded dataset
        """
        if not hasattr(self, "ms_object"):
            print("Load data first")
            return
        self.segmentation_window = SegmentationWindow(self)
        self._tag_title(self.segmentation_window)
        self.segmentation_window.show()

    def open_online_window(self):
        """
        Opens an [OnlineSearchWindow] for annotating an m/z
        """
        if not hasattr(self, "ms_object"):
            print("Load data first")
            return
        self.online_window = OnlineSearchWindow(self)
        self._tag_title(self.online_window)
        self.online_window.show()

    def open_chat_window(self):
        """
        Opens the [ChatWindow] (analysis agent)
        """
        if not hasattr(self, "ms_object"):
            print("Load data first")
            return
        if getattr(self, "chat_window", None) is None:
            self.chat_window = ChatWindow(self)
        self.chat_window.show()
        self.chat_window.raise_()

    def open_registration_window(self):
        """
        Opens a [RegistrationWindow] for the loaded dataset
        """
        if not hasattr(self, "ms_object"):
            print("Load data first")
            return
        self.registration_window = RegistrationWindow(self)
        self._tag_title(self.registration_window)
        self.registration_window.show()

    def open_patterns_window(self):
        """
        Opens a [PatternsWindow] for targeted images / selected layers
        """
        if not hasattr(self, "ms_object"):
            print("Load data first")
            return
        self.patterns_window = PatternsWindow(self)
        self._tag_title(self.patterns_window)
        self.patterns_window.show()

    def select_database(self):
        """
        Opens a [DatabaseWindow]
        """
        self.database_window = DatabaseWindow(self)
        self.database_window.show()

    def display_image(self, mz, tolerance=None):
        """
        Replaces/Adds new image layer with selected m/z & tolerance

        Parameters
        ----------
        mz : str
            the m/z value to calculate the image for
        tolerance : float
            the tolerance for the m/z value
        """
        if mz == "":
            return
        mz = float(mz)
        if tolerance == None:
            tolerance = float(self.lineedit_mz_range.text())
        try:
            image = self.ms_object.get_ion_image(mz, tolerance)
        except AttributeError:
            return
        self.SCALE_FACTOR = int(math.sqrt(5000000 / image.size))
        width = image.shape[1] * self.SCALE_FACTOR
        height = image.shape[0] * self.SCALE_FACTOR
        dims = (height, width)
        image = cv2.resize(image, None, fx = self.SCALE_FACTOR, fy = self.SCALE_FACTOR, interpolation = cv2.INTER_NEAREST)
        print(f"scaling image with factor {self.SCALE_FACTOR} for a total of {image.size} pixels")
        tag = self.dataset_tag
        ds = self.active_dataset
        metadata = {"mz": float(mz), "tol": float(tolerance)}
        if tag:
            metadata.update(dataset=tag, dataset_name=ds.name)
        if self.radio_btn_replace_layer.isChecked():
            try:
                self.viewer.layers.remove(layer_name("main view", tag))
            except ValueError:
                pass
            layer = self.viewer.add_image(
                image, name=layer_name("main view", tag), colormap="inferno",
                metadata=metadata,
            )
        else:
            layername = (
                "m/z "
                + str(round(mz - tolerance, 3))
                + " - "
                + str(round(mz + tolerance, 3))
            )
            layer = self.viewer.add_image(
                image, name=layer_name(layername, tag), colormap="inferno",
                metadata=metadata,
            )
        
        def on_colormap_change(event):
            self.add_colorbar(event.source)
        layer.events.colormap.connect(on_colormap_change)

        self.add_colorbar(layer)
        # the colorbar layer takes the selection; give it back to the image
        self.viewer.layers.selection.select_only(layer)

    def add_colorbar(self, layer):
        """
        Adds a colorbar for the image
        """
        try:
            self.viewer.layers.remove("colorbar")
        except ValueError:
            pass

        dims = (layer.data.shape[0], layer.data.shape[1])
        colorbar = self.generate_colorbar(layer, dims, self.SCALE_FACTOR)
        layer = self.viewer.add_image(colorbar, name = "colorbar", rgb = True)
        self.viewer.layers.move(self.viewer.layers.index(layer))
        self.viewer.layers.select_next(len(self.viewer.layers) - 1)

    def generate_colorbar(self, layer, dims, scale_factor):
        """
        Generates a colorbar for the image

        Parameters
        ----------
        layer : Image
            the image to generate the colorbar for
        dims : tuple
            dimensions of the image (height, width)
        scale_factor : int
            the scale factor of the image
        """
        colorbar_horizontal = layer.colormap.colorbar[0]
        height, width = dims

        zeros = np.zeros((height, width, 4), dtype="uint8")
        bottom = width > height
        colorbar = np.asarray([colorbar_horizontal])
        if bottom:
            fx = int(width / colorbar.shape[1])
            fy = scale_factor * max(1, int(width / scale_factor / colorbar.shape[1] / 3))
            colorbar = cv2.resize(
                colorbar,
                None,
                fx=fx,
                fy=fy,
                interpolation=cv2.INTER_NEAREST,
            )
            colorbar = np.pad(
                colorbar,
                [(2 * fy, 2 * fx), (0, zeros.shape[1] - colorbar.shape[1]), (0, 0)],
                mode="constant",
            )
            colorbar = np.concatenate((zeros, colorbar), 0)
        else:
            colorbar = np.rot90(colorbar)
            fy = int(height / colorbar.shape[0])
            fx = scale_factor * max(1, int(height / scale_factor / colorbar.shape[0] / 3))
            colorbar = cv2.resize(
                colorbar,
                None,
                fx=fx,
                fy=fy,
                interpolation=cv2.INTER_NEAREST,
            )
            if zeros.shape[0] < colorbar.shape[0]:
                zeros = np.pad(
                    zeros,
                    [(0, colorbar.shape[0] - zeros.shape[0]), (0, 0), (0, 0)],
                )
            colorbar = np.pad(
                colorbar,
                [(0, zeros.shape[0] - colorbar.shape[0]), (2 * fx, 6 * fy), (0, 0)],
                mode="constant",
            )
            colorbar = np.concatenate((zeros, colorbar), 1)
        
        img = Image.fromarray(colorbar)
        draw = ImageDraw.Draw(img)
        minimum = np.min(layer.data)
        maximum = np.max(layer.data)
        fontsize = max(fx, fy)
        print(f"fontsize: {fontsize}")
        font_path = os.path.dirname(os.path.realpath(__file__))+ "/fonts/DejaVuSans.ttf"
        font = ImageFont.truetype(font_path, fontsize)
        if bottom:
            posx = colorbar.shape[0] - fontsize
            draw.text((0, posx), "{:.0e}".format(minimum), (255, 255, 255), font = font)
            draw.text((colorbar.shape[1] / 2 - fontsize * 1.75, posx), "{:.0e}".format((maximum - minimum) / 2), (255, 255, 255), font = font)
            draw.text((colorbar.shape[1] - fontsize * 3.5, posx), "{:.0e}".format(maximum), (255, 255, 255), font = font)
        else:
            posy = colorbar.shape[1] - 5 * fontsize
            draw.text((posy, 0), "{:.0e}".format(maximum), (255, 255, 255), font = font) # if scale factor changes this will break
            draw.text((posy, (colorbar.shape[0] - fontsize) / 2), "{:.0e}".format((maximum - minimum) / 2), (255, 255, 255), font = font)
            draw.text((posy, colorbar.shape[0] - fontsize), "{:.0e}".format(minimum), (255, 255, 255), font = font)
        colorbar = np.asarray(img)
        return colorbar

    # Sets MAldiMsData object
    def set_data(self, ms_data, data):
        """
        Set MSObject and the current spectrum data as attributes. Writes mean spectrum

        Parameters
        ----------
        ms_data : Maldi_MS
            Maldi_MS object holding the metadata of the loaded imzML file
        data : list
            Arrays of X/Y coordinates of spectrum
        """
        self.ms_object = ms_data
        self.current_spectrum = np.array(data)

    def update_mzs(self):
        """
        Updates the m/z values displayed in the combobox to match those selected from the databases
        """
        if self.combobox_adduct.count() == 0:
            return
        self.combobox_mz.clear()
        adduct = self.combobox_adduct.currentText()
        if adduct == "exact mass":
            self.modified_metabolites = self.metabolites
        else:
            self.recalculate_masses(adduct)
        self.combobox_mz.addItems(list(self.modified_metabolites))
        self.filter_mzs()
        
    def recalculate_masses(self, adduct:str):
        """Ion m/z of every database entry for the adduct (see _adducts)."""
        self.modified_metabolites = {}
        for metabolite in self.metabolites:
            modified_metabolite = str(round(
                mz_from_neutral(float(metabolite), adduct), 4))
            self.modified_metabolites[modified_metabolite] = self.metabolites[metabolite]

    def display_description(self, mz):
        """
        Adds the description of the metabolite to the label

        Parameters
        ----------
        mz : String
            m/z of the currently selected metabolite
        """
        if mz == "":
            self.label_mz_annotation.setText("")
            self.label_mz_annotation.setToolTip("")
            return
        try:
            name = self.modified_metabolites[str(mz)][0][0]
        except ValueError:
            return
        self.label_mz_annotation.setText(name)
        description = self.modified_metabolites[str(mz)][0][1]
        self.label_mz_annotation.setToolTip(description)

    def filter_mzs(self):
        """
        Filters the metabolites' m/z values displayed in the self.combobox_mz to display only those
        matching the filter_text. Checks m/z value, name and description.
        """
        filter_text = self.lineedit_mz_filter.text().lower()
        self.combobox_mz.clear()
        for entry in self.modified_metabolites:
            string_list = [str(entry).lower()]
            string_list.extend(
                [metabolite[0].lower() for metabolite in self.modified_metabolites[str(entry)]]
            )
            string_list.extend(
                [metabolite[1].lower() for metabolite in self.modified_metabolites[str(entry)]]
            )
            if self.has_substring(string_list, filter_text):
                self.combobox_mz.addItem(entry)

    def has_substring(self, string_list, query):
        """
        Checks if any of the strings in string_list contain the query

        Parameters
        ----------
        string_list : list
            list of strings to check
        query : str
            string to check for in string_list
        """
        for string in string_list:
            if query in string:
                return True
        return False

    def display_image_from_plot(self):
        """
        Displays image of the currently displayed m/z range in the plot
        """
        if not hasattr(self, "current_spectrum"):
            return
        low, high = self.get_plot_limits()
        tolerance = (high - low) / 2
        mz = (high + low) / 2
        self._suppress_zoom = True  # keep the current spectrum view
        try:
            self.display_image(mz, tolerance)
        finally:
            self._suppress_zoom = False

    def select_roi(self):
        self.btn_roi_mean.show()
        self.btn_select_roi.hide()
        if not "ROI" in self.viewer.layers:
            # same size as the displayed (upscaled) ion images, whatever the
            # display mode; calculate_roi_mean_spectrum divides by SCALE_FACTOR
            coords = self.ms_object.coordinates
            ny = int(max(c[1] for c in coords)) * self.SCALE_FACTOR
            nx = int(max(c[0] for c in coords)) * self.SCALE_FACTOR
            self.viewer.add_labels(np.zeros((ny, nx), dtype=int), name="ROI")
        roi_layer = self.viewer.layers[self.viewer.layers.index("ROI")]
        napari.viewer.current_viewer().layers.select_all()
        napari.viewer.current_viewer().layers.selection.select_only(roi_layer)
        roi_layer.mode = "paint"

    def calculate_roi_mean_spectrum(self):
        self.btn_select_roi.show()
        self.btn_roi_mean.hide()
        try:
            roi_layer = self.viewer.layers[self.viewer.layers.index("ROI")]
        except ValueError:
            print("Please don't remove the ROI layer")
            return
        index_lists = np.nonzero(roi_layer.data)
        indices = []
        for i in range(len(index_lists[0])):
            indices.append([
                int(round(index_lists[0][i] / self.SCALE_FACTOR)) + 1,
                int(round(index_lists[1][i] / self.SCALE_FACTOR)) + 1
            ])

        self._roi_n = len(
            {
                self.ms_object.get_index(y, x)
                for y, x in indices
                if self.ms_object.get_index(y, x) >= 0
            }
        )
        worker = spectre_du_roi(self.ms_object, indices)
        worker.returned.connect(self.display_roi_mean_spectrum)
        worker.start()

    def display_roi_mean_spectrum(self, spectrum):
        spectrum = np.asarray(spectrum)
        self.current_spectrum = spectrum
        normalized = f"Normalized ({self.ms_object.norm_type})"
        title = (
            f"{normalized if self.ms_object.is_norm else 'Original'} ROI mean"
            f" ({getattr(self, '_roi_n', '?')} pixels)"
        )
        self.plot_spectrum(spectrum, title)

    def _mean_key(self):
        """Cache key of the true mean spectrum: normalization AND processing
        steps (noise reduction / hotspot removal also change the spectrum)."""
        ms = self.ms_object
        return (ms.norm_type, repr(list(getattr(ms, "processing_log", []))))

    def calculate_true_mean_spectrum(self):
        """
        Calculates the true mean spectrum if necessary, then calls for the spectrum to be displayed
        """
        if self._mean_key() not in self.mean_spectra:
            print("calculating..")
            worker = get_true_mean_spec(self.ms_object)
            worker.returned.connect(self.display_true_mean_spectrum)
            worker.start()
        else:
            print("using existing spectrum")
            spectrum = self.mean_spectra[self._mean_key()]
            normalized = f"Normalized ({self.ms_object.norm_type})"
            title = (
                f"{normalized if self.ms_object.is_norm else 'Original'} "
                f"true mean ({self.ms_object.num_spectra} pixels)"
            )
            self.plot_spectrum(spectrum, title)
            self.current_spectrum = spectrum

    def display_true_mean_spectrum(self, spectrum):
        """
        Displays the true mean spectrum and writes it to variable

        Parameters
        ----------
        spectrum : list
            true mean spectrum
        """
        spectrum = np.asarray(spectrum)
        self.mean_spectra[self._mean_key()] = spectrum
        self.current_spectrum = spectrum
        normalized = f"Normalized ({self.ms_object.norm_type})"
        title = (
            f"{normalized if self.ms_object.is_norm else 'Original'} "
            f"true mean ({self.ms_object.num_spectra} pixels)"
        )
        self.plot_spectrum(spectrum, title)

    def export_spectrum_data(self):
        """
        Exports the current spectrum data to csv
        """
        file = save_dialog(self, "*.csv")
        if file[0] == "":
            # No file path + name chosen
            return

        csvfile = open(file[0], "w", newline="")
        writer = csv.writer(csvfile)
        writer.writerow(["m/z", "intensity"])

        low, high = self.get_plot_limits()
        min_bound_data = self.current_spectrum[
            :, self.current_spectrum[0, :] >= low
        ]
        displayed_data = min_bound_data[:, min_bound_data[0, :] <= high]
        for i in range(len(displayed_data[0])):
            data = [displayed_data[0, i], displayed_data[1, i]]
            writer.writerow(data)
        csvfile.close()
        print("export complete")

    def export_spectrum_plot(self):
        """
        Exports the current spectrum as [insert file format here]
        """
        file = save_dialog(self, "*.png")
        if file[0] == "":
            # No file path + name chosen
            return

        self.canvas.print_figure(file[0])
        print("image has been saved!")
        
    def update_adducts(self):
        """
        Updates the list of adducts
        """
        self.combobox_adduct.clear()
        if self.combobox_charge.currentText() == "positive":
            self.combobox_adduct.addItems(POSITIVE)
        elif self.combobox_charge.currentText() == "negative":
            self.combobox_adduct.addItems(NEGATIVE)
        else:
            self.combobox_adduct.addItems(["exact mass"])
        
    def reset(self):
        self.selected_databases = []
        self.update_database_label()
        self.ms_object = None
        self.current_spectrum = None
        for ax in self.canvas.figure.axes:
            ax.clear()
        self._style_axes()

        self.canvas.draw()
