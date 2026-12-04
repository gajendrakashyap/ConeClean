import os
import pytest
from PyQt6 import QtWidgets

# Ensure offscreen Qt platform is used in tests
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from gui.app import RealtimeAnonymizerGUI


def test_gui_initialization():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    window = RealtimeAnonymizerGUI()
    assert window is not None
    assert window.windowTitle() == "ConeClean — Real-Time Ultrasound Anonymizer & 3D Slicer Bridge"
    assert window.slider_margin.value() == 0

    # Test view mode switching
    window.change_view_mode("Anonymized Only")
    assert window.view_mode == "Anonymized Only"
    assert window.container_raw.isHidden()
    assert not window.container_anon.isHidden()

    window.close()
