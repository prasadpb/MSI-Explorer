import os
from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QScrollArea,
    QLabel,
    QCheckBox,
    QPushButton,
    QGroupBox,
    QMessageBox,
)

from ._dbio import read_database
from ._writer import create_new_database, write_file
from ._reader import select_directory


class DatabaseWindow(QWidget):
    """
    A (QWidget) window to select databases from a directory and pass the
    values from those databases to its parent


    Attributes
    ----------
    parent : QWidget
        This widget's parent widget
    buttons_widget : QWidget
        Container to hold/position the buttons at the bottom of the widget

    Methods
    -------
    read_database_files()
        Reads database files, re-displays all databases for selection
    add_database()
        Adds a template database
    delete_database()
        Allows user to select file to delete
    return_values()
        Reads data from selected databases, sets data in parent widget and triggers update
    """

    def __init__(self, parent):
        """
        Parameters
        ----------
        parent : QWidget
            This widget's parent widget
        """
        super().__init__()
        self.setLayout(QVBoxLayout())

        self.parent = parent
        self.config_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "databases.conf"
        )
        with open(self.config_file) as f:
            self.db_directory = f.readline()
        if self.db_directory == "":
            self.db_directory = (
                f"{os.path.dirname(os.path.abspath(__file__))}/"
            )

        self.hidden_databases_conf_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "hidden_databases.conf"
        )

        ### QObjects
        # Label
        self.label_database = QLabel("Databases")

        # Buttons
        btn_add_database = QPushButton("Add")
        btn_confirm = QPushButton("Confirm")
        btn_set_path = QPushButton("Set path")
        btn_hide_database = QPushButton("Hide")
        btn_show_all_databases = QPushButton("Show all")

        btn_add_database.clicked.connect(self._add_database)
        btn_confirm.clicked.connect(self._return_values)
        btn_set_path.clicked.connect(self.change_path)
        btn_hide_database.clicked.connect(self.hide_database)
        btn_show_all_databases.clicked.connect(self.show_all_databases)

        # QGroupBox
        self.groupbox_data = QGroupBox()
        self.groupbox_data.setLayout(QHBoxLayout())

        self.buttons_widget = QWidget()
        self.buttons_widget.setLayout(QHBoxLayout())
        self.buttons_widget.layout().addWidget(btn_add_database)
        self.buttons_widget.layout().addWidget(btn_hide_database)
        self.buttons_widget.layout().addWidget(btn_set_path)
        self.buttons_widget.layout().addWidget(btn_show_all_databases)
        self.buttons_widget.layout().addWidget(btn_confirm)

        self.groupbox_data.layout().addWidget(self.buttons_widget)

        ### Organize objects via widgets

        self.scrollarea = QScrollArea()
        self.scrollarea.setWidgetResizable(True)
        self.scrollarea.setWidget(self.groupbox_data)
        self.layout().addWidget(self.scrollarea)
        self._read_database_files()

    def _read_database_files(self):
        """
        Reads database files, re-displays all databases for selection
        """
        new_data = QGroupBox()
        new_data.setLayout(QVBoxLayout())
        new_data.layout().addWidget(self.label_database)

        with open(self.hidden_databases_conf_file) as f:
            self.hidden_databases = f.readlines()

        self.checkboxes = []
        for file in os.listdir(self.db_directory):
            if not file.lower().endswith((".csv", ".xlsx")):
                continue
            print(f"found {file}")
            if f"{file}\n" in self.hidden_databases:
                print(f"skipping {file}")
                continue
            checkbox = QCheckBox(os.path.splitext(file)[0])
            checkbox.file_name = file
            self.checkboxes.append(checkbox)
            new_data.layout().addWidget(checkbox)
        
        new_data.layout().addWidget(self.buttons_widget)
        self.scrollarea.setWidget(new_data)
        self.groupbox_data = new_data

    def _add_database(self):
        """
        Adds a template database
        """
        create_new_database(self.db_directory)
        self._read_database_files()

    def hide_database(self):
        for checkbox in self.checkboxes:
            if checkbox.isChecked():
                write_file(
                    self.hidden_databases_conf_file,
                    getattr(checkbox, "file_name", checkbox.text() + ".csv"),
                    True,
                )
        self._read_database_files()

    def change_path(self):
        path = f"{select_directory(self)}/"
        if path == "/":
            return
        self.db_directory = path
        write_file(self.config_file, path, newline=False)
        self._read_database_files()

    def show_all_databases(self):
        write_file(self.hidden_databases_conf_file, "")
        self._read_database_files()

    def _return_values(self):
        """
        Reads data from selected databases, sets data in parent widget and triggers update
        """
        try:
            metabolites = {}
            problems = []
            for checkbox in self.checkboxes:
                if not checkbox.isChecked():
                    continue
                path = self.db_directory + getattr(
                    checkbox, "file_name", checkbox.text() + ".csv")
                entries, skipped = read_database(path)
                if skipped:
                    problems.append((checkbox.text(), skipped))
                for mz, name, description in entries:
                    # handle potential m/z collision
                    known = metabolites.setdefault(mz, [])
                    if (name, description) not in known:
                        known.append((name, description))

            key_list = sorted(metabolites, key=float)
            metabolites_sorted = {key: metabolites[key] for key in key_list}
            self.parent.metabolites = metabolites_sorted
            self.parent.modified_metabolites = self.parent.metabolites
            self.parent.update_mzs()
            self.parent.selected_databases = [
                c.text() for c in self.checkboxes if c.isChecked()
            ]
            self.parent.update_database_label()
        except Exception as error:  # keep the plug-in usable
            QMessageBox.warning(
                self, "Database could not be loaded", f"{type(error).__name__}: {error}"
            )
            return
        if problems:
            lines = []
            for name, skipped in problems:
                lines.append(f"{name}: {len(skipped)} row(s) skipped")
                for line_number, row in skipped[:5]:
                    lines.append(f"   line {line_number}: {', '.join(row)[:80]}")
            QMessageBox.information(
                self,
                "Some database rows were skipped",
                "The first column must be the m/z value.\n\n" + "\n".join(lines),
            )
        self.close()
