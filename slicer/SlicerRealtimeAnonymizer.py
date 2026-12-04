"""
3D Slicer Scripted Loadable Module for Real-Time Ultrasound Anonymization.
Can be loaded directly into 3D Slicer (Developer Tools -> Extension Wizard -> Add Module,
or by adding this directory to Slicer's Additional Module Paths).
"""

import os
from typing import Optional
import numpy as np

try:
    import slicer
    from slicer.ScriptedLoadableModule import (
        ScriptedLoadableModule,
        ScriptedLoadableModuleLogic,
        ScriptedLoadableModuleWidget,
    )
    import qt
    import ctk
except ImportError:
    # Allow importing outside 3D Slicer for linting and testing
    slicer = None
    ScriptedLoadableModule = object
    ScriptedLoadableModuleWidget = object
    ScriptedLoadableModuleLogic = object


class SlicerRealtimeAnonymizer(ScriptedLoadableModule):
    """Module metadata for 3D Slicer."""

    def __init__(self, parent):
        if ScriptedLoadableModule != object:
            ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Real-Time Ultrasound Anonymizer"
        self.parent.categories = ["Ultrasound", "Informatics"]
        self.parent.dependencies = []
        self.parent.contributors = ["MONAI Ultrasound Working Group / Community"]
        self.parent.helpText = (
            "Real-time de-identification of ultrasound sequences and live streams "
            "using AI/geometric fan sector segmentation to mask burned-in PHI."
        )
        self.parent.acknowledgementText = "Developed for real-time ultrasound de-identification."


class SlicerRealtimeAnonymizerWidget(ScriptedLoadableModuleWidget):
    """User Interface for the 3D Slicer Module."""

    def setup(self):
        if ScriptedLoadableModuleWidget != object:
            ScriptedLoadableModuleWidget.setup(self)

        self.logic = SlicerRealtimeAnonymizerLogic()

        # UI Components
        parametersCollapsibleButton = ctk.ctkCollapsibleButton()
        parametersCollapsibleButton.text = "De-Identification Parameters"
        self.layout.addWidget(parametersCollapsibleButton)

        parametersFormLayout = qt.QFormLayout(parametersCollapsibleButton)

        # Input Volume / Sequence Selector
        self.inputSelector = slicer.qMRMLNodeComboBox()
        self.inputSelector.nodeTypes = ["vtkMRMLVectorVolumeNode", "vtkMRMLScalarVolumeNode"]
        self.inputSelector.selectNodeUponCreation = True
        self.inputSelector.addEnabled = False
        self.inputSelector.removeEnabled = False
        self.inputSelector.noneEnabled = False
        self.inputSelector.showHidden = False
        self.inputSelector.showChildNodeTypes = False
        self.inputSelector.setMRMLScene(slicer.mrmlScene)
        self.inputSelector.setToolTip("Select the input ultrasound volume or video sequence.")
        parametersFormLayout.addRow("Input Ultrasound Volume: ", self.inputSelector)

        # Output Volume Selector
        self.outputSelector = slicer.qMRMLNodeComboBox()
        self.outputSelector.nodeTypes = ["vtkMRMLVectorVolumeNode", "vtkMRMLScalarVolumeNode"]
        self.outputSelector.selectNodeUponCreation = True
        self.outputSelector.addEnabled = True
        self.outputSelector.removeEnabled = True
        self.outputSelector.renameEnabled = True
        self.outputSelector.noneEnabled = False
        self.outputSelector.showHidden = False
        self.outputSelector.setMRMLScene(slicer.mrmlScene)
        self.outputSelector.setToolTip("Select or create the output anonymized volume node.")
        parametersFormLayout.addRow("Output Anonymized Volume: ", self.outputSelector)

        # Margin Adjustment Slider
        self.marginSlider = ctk.ctkSliderWidget()
        self.marginSlider.minimum = -30
        self.marginSlider.maximum = 30
        self.marginSlider.value = 0
        self.marginSlider.setToolTip("Expand or shrink the fan boundary to avoid clipping tissue.")
        parametersFormLayout.addRow("Fan Margin (px): ", self.marginSlider)

        # Real-time Observer Toggle Button
        self.applyButton = qt.QPushButton("Anonymize Current Volume")
        self.applyButton.toolTip = "Run one-time fan masking on current volume."
        parametersFormLayout.addRow(self.applyButton)
        self.applyButton.connect("clicked(bool)", self.onApplyButton)

        self.liveObserverButton = qt.QPushButton("Start Live Real-Time Anonymizer")
        self.liveObserverButton.setCheckable(True)
        self.liveObserverButton.toolTip = "Automatically anonymizes incoming frames as the volume is modified."
        parametersFormLayout.addRow(self.liveObserverButton)
        self.liveObserverButton.connect("toggled(bool)", self.onLiveToggled)

        self.layout.addStretch(1)

    def onApplyButton(self):
        inputNode = self.inputSelector.currentNode()
        outputNode = self.outputSelector.currentNode()
        if not inputNode or not outputNode:
            slicer.util.errorDisplay("Please select both an input and output volume node.")
            return

        self.logic.anonymize_volume(inputNode, outputNode, margin=int(self.marginSlider.value))

    def onLiveToggled(self, checked):
        inputNode = self.inputSelector.currentNode()
        outputNode = self.outputSelector.currentNode()
        if checked:
            if not inputNode or not outputNode:
                slicer.util.errorDisplay("Select input and output volume nodes before enabling live mode.")
                self.liveObserverButton.setChecked(False)
                return
            self.liveObserverButton.text = "Stop Live Real-Time Anonymizer"
            self.logic.start_live_observation(inputNode, outputNode, margin=int(self.marginSlider.value))
        else:
            self.liveObserverButton.text = "Start Live Real-Time Anonymizer"
            self.logic.stop_live_observation()


class SlicerRealtimeAnonymizerLogic(ScriptedLoadableModuleLogic):
    """Backend processing logic inside 3D Slicer."""

    def __init__(self):
        if ScriptedLoadableModuleLogic != object:
            ScriptedLoadableModuleLogic.__init__(self)
        self.observedNode = None
        self.observerTag = None
        self.outputNode = None
        self.margin = 0
        self.cached_mask = None

    def compute_fan_mask(self, slice_2d: np.ndarray) -> np.ndarray:
        """Fast adaptive morphological fan detection on a 2D slice."""
        import cv2

        if slice_2d.ndim == 3:
            gray = cv2.cvtColor(slice_2d, cv2.COLOR_RGB2GRAY)
        else:
            gray = slice_2d

        h, w = gray.shape[:2]

        # Estimate background floor from corners
        c_sz = max(10, min(h, w) // 25)
        c_tl = gray[:c_sz, :c_sz]
        c_tr = gray[:c_sz, -c_sz:]
        c_bl = gray[-c_sz:, :c_sz]
        c_br = gray[-c_sz:, -c_sz:]
        corner_medians = sorted([float(np.median(c)) for c in (c_tl, c_tr, c_bl, c_br)])
        bg_level = corner_medians[1]
        base_thresh = max(int(bg_level) + 14, 18)

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_size = max(15, min(h, w) // 25)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        mask = np.zeros_like(gray, dtype=np.uint8)
        min_area = h * w * 0.08
        max_area_ratio = 0.82

        for t in [base_thresh, base_thresh + 12, base_thresh + 24, 50]:
            _, thresh = cv2.threshold(blurred, t, 255, cv2.THRESH_BINARY)
            opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_k)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_k)

            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
                if valid_contours:
                    largest = max(valid_contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest)
                    if area < (h * w * max_area_ratio):
                        hull = cv2.convexHull(largest)
                        cv2.drawContours(mask, [hull], -1, 255, thickness=-1)
                        break

        if np.count_nonzero(mask) == 0:
            mask.fill(255)
        return mask

    def anonymize_volume(self, inputNode, outputNode, margin: int = 0):
        """Processes volume data in-place."""
        import cv2

        input_arr = slicer.util.arrayFromVolume(inputNode)
        # Slicer vector volume shape is typically (1, H, W, 3) or (H, W, 3) or scalar (1, H, W)
        output_arr = input_arr.copy()

        # Handle 2D video frame or multi-slice volume
        sample_slice = input_arr[0] if input_arr.ndim >= 3 else input_arr
        if self.cached_mask is None or self.cached_mask.shape != sample_slice.shape[:2]:
            self.cached_mask = self.compute_fan_mask(sample_slice)

        active_mask = self.cached_mask.copy()
        if margin != 0:
            k = abs(margin) * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            if margin > 0:
                active_mask = cv2.dilate(active_mask, kernel)
            else:
                active_mask = cv2.erode(active_mask, kernel)

        # Apply mask
        if output_arr.ndim == 4:  # (1, H, W, 3)
            output_arr[0][active_mask == 0] = 0
        elif output_arr.ndim == 3 and output_arr.shape[-1] == 3:  # (H, W, 3)
            output_arr[active_mask == 0] = 0
        elif output_arr.ndim == 3:  # (1, H, W)
            output_arr[0][active_mask == 0] = 0

        slicer.util.updateVolumeFromArray(outputNode, output_arr)

    def start_live_observation(self, inputNode, outputNode, margin: int = 0):
        self.stop_live_observation()
        self.observedNode = inputNode
        self.outputNode = outputNode
        self.margin = margin
        self.observerTag = self.observedNode.AddObserver(
            slicer.vtkMRMLVolumeNode.ImageDataModifiedEvent, self.on_input_modified
        )

    def on_input_modified(self, caller, event):
        if self.observedNode and self.outputNode:
            self.anonymize_volume(self.observedNode, self.outputNode, margin=self.margin)

    def stop_live_observation(self):
        if self.observedNode and self.observerTag:
            self.observedNode.RemoveObserver(self.observerTag)
        self.observedNode = None
        self.observerTag = None
        self.cached_mask = None
