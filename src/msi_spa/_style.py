"""Look shared by the napari-MSI windows."""
WINDOW_TITLE = "napari-MSI Spatial Explorer"
LOGO_PATH_PARTS = ("ressources", "logo_icon.png")
ACCENT = "#2f6fed"
STYLE = """
QWidget#msi_window { background: #f4f5f8; }
QWidget#msi_window QLabel { color: #2b2f36; }
QLabel#msi_title { font-size: 17px; font-weight: 700; color: #1b2330; }
QLabel#msi_subtitle { color: #6b7482; }
QLabel[role="section"] { color: #6b7482; font-size: 10px; font-weight: 700;
                         letter-spacing: 1px; }
QLabel[role="hint"] { color: #6b7482; }
QFrame#msi_card { background: #ffffff; border: 1px solid #e1e4ea;
                  border-radius: 10px; }
QFrame#msi_card QLabel { background: transparent; }
QPushButton { background: #ffffff; border: 1px solid #cdd3dc;
              border-radius: 6px; padding: 5px 12px; color: #1f2430; }
QPushButton:hover { background: #eef3ff; border-color: #7aa2f7; }
QPushButton:pressed { background: #dde8ff; }
QPushButton:disabled { color: #a0a7b3; background: #f0f1f4;
                       border-color: #e1e4ea; }
QPushButton[accent="true"] { background: #2f6fed; color: #ffffff;
                             border: 1px solid #2f6fed; font-weight: 600; }
QPushButton[accent="true"]:hover { background: #2559c7;
                                   border-color: #2559c7; }
QPushButton[accent="true"]:disabled { background: #b9c9ee; color: #ffffff;
                                      border-color: #b9c9ee; }
QLineEdit, QComboBox { background: #ffffff; border: 1px solid #cdd3dc;
                       border-radius: 6px; padding: 3px 8px;
                       min-height: 20px; color: #1f2430; }
QLineEdit:focus, QComboBox:focus { border-color: #2f6fed; }
QLineEdit:disabled, QComboBox:disabled { background: #f0f1f4;
                                         color: #a0a7b3; }
QRadioButton { spacing: 6px; color: #2b2f36; }
QSplitter::handle:vertical { background: #d3d8e0; height: 6px;
                             margin: 2px 30%; border-radius: 3px; }
QSplitter::handle:vertical:hover { background: #7aa2f7; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { width: 10px; background: transparent; }
QScrollBar::handle:vertical { background: #c3c9d4; border-radius: 5px;
                              min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
