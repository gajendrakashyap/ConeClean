"""
Interactive Real-Time Ultrasound Anonymization & De-Identification GUI.
Built with PyQt6, OpenCV, and OpenIGTLink.
Features:
- Responsive, non-overlapping 2-row header & 3-card bottom control layout.
- Interactive 3-Point Fan & 2-Point Box landmark calibration.
- Real-time video clip, DICOM cine, and live video capture de-identification.
- Adaptive heuristic (~0.1ms) & Deep learning (UltrasoundFanUNet ONNX) engines.
- Real-time OpenIGTLink streaming into 3D Slicer.
"""

import os
import sys
import time
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from core.anonymizer import RealtimeUltrasoundAnonymizer, decode_dicom_pixels
from core.geometry import compute_rectangular_mask, compute_sector_mask_3pt
from core.openigtl_streamer import OpenIGTLinkStreamer
from core.synthetic_data import generate_synthetic_dicom_file, generate_synthetic_video_clip

try:
    import pydicom
except ImportError:
    pydicom = None


class InteractiveImageLabel(QtWidgets.QLabel):
    """
    Subclass of QLabel that captures mouse clicks to define manual calibration landmarks:
    - 3-Point Sector: Apex -> Left Arc -> Right Arc
    - 2-Point Box: Top-Left -> Bottom-Right
    """
    point_clicked = QtCore.pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_shape: Optional[Tuple[int, int]] = None  # (H, W)
        self.calibration_active: bool = False
        self.setMouseTracking(True)

    def set_image_shape(self, shape: Tuple[int, int]):
        self.image_shape = shape

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if (
            self.calibration_active
            and self.image_shape is not None
            and event.button() == QtCore.Qt.MouseButton.LeftButton
        ):
            pos = event.position()
            mw, mh = pos.x(), pos.y()
            lw, lh = self.width(), self.height()
            ih, iw = self.image_shape[:2]

            scale = min(lw / float(iw), lh / float(ih))
            disp_w = iw * scale
            disp_h = ih * scale
            offset_x = (lw - disp_w) / 2.0
            offset_y = (lh - disp_h) / 2.0

            if offset_x <= mw <= (offset_x + disp_w) and offset_y <= mh <= (offset_y + disp_h):
                img_x = int(round((mw - offset_x) / scale))
                img_y = int(round((mh - offset_y) / scale))
                img_x = max(0, min(iw - 1, img_x))
                img_y = max(0, min(ih - 1, img_y))
                self.point_clicked.emit(img_x, img_y)

        super().mousePressEvent(event)


class VideoProcessingWorker(QtCore.QThread):
    """
    Background worker thread reading frames from video file, DICOM cine, or live capture,
    running real-time fan segmentation and anonymization, and transmitting frames.
    """
    frame_ready = QtCore.pyqtSignal(np.ndarray, np.ndarray, np.ndarray, float, float)
    playback_position = QtCore.pyqtSignal(int, int)
    playback_finished = QtCore.pyqtSignal()

    def __init__(self, anonymizer: RealtimeUltrasoundAnonymizer, streamer: OpenIGTLinkStreamer):
        super().__init__()
        self.anonymizer = anonymizer
        self.streamer = streamer
        self.running = False
        self.paused = False
        self.loop = True
        self.source: Optional[Union[str, int]] = None
        self.is_dicom = False
        self.dicom_frames: Optional[np.ndarray] = None
        self.target_frame_idx: int = -1
        self.margin_dilation: int = 0
        self.lock = QtCore.QMutex()

    def set_source(self, source: Union[str, int]):
        self.lock.lock()
        self.source = source
        is_dcm = False
        if isinstance(source, str) and os.path.isfile(source) and pydicom is not None:
            if source.lower().endswith(".dcm"):
                is_dcm = True
            else:
                try:
                    is_dcm = pydicom.misc.is_dicom(source)
                except Exception:
                    is_dcm = False

        self.is_dicom = is_dcm
        self.dicom_frames = None
        self.target_frame_idx = -1
        self.anonymizer.reset()

        if self.is_dicom and pydicom is not None:
            try:
                ds = pydicom.dcmread(source)
                arr = decode_dicom_pixels(ds)
                if arr.ndim == 4:
                    self.dicom_frames = arr  # (Frames, H, W, C)
                elif arr.ndim == 3 and arr.shape[2] not in (1, 3):
                    self.dicom_frames = arr  # (Frames, H, W)
                else:
                    self.dicom_frames = np.expand_dims(arr, axis=0)
            except Exception as e:
                print(f"[Worker] Error reading DICOM: {e}")
                self.is_dicom = False
        self.lock.unlock()

    def seek_to_frame(self, frame_idx: int):
        self.lock.lock()
        self.target_frame_idx = frame_idx
        self.lock.unlock()

    def set_margin_dilation(self, val: int):
        self.margin_dilation = val

    def run(self):
        self.running = True
        cap = None
        current_frame_idx = 0
        total_frames = 0
        fps = 30.0

        if not self.is_dicom:
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                stream_fps = cap.get(cv2.CAP_PROP_FPS)
                if stream_fps > 5.0 and stream_fps < 120.0:
                    fps = stream_fps
        else:
            if self.dicom_frames is not None:
                total_frames = len(self.dicom_frames)

        frame_duration = 1.0 / max(fps, 1.0)
        prev_tick = time.perf_counter()

        while self.running:
            if self.paused and self.target_frame_idx < 0:
                self.msleep(20)
                continue

            frame_start = time.perf_counter()

            # Handle seeking
            if self.target_frame_idx >= 0:
                current_frame_idx = self.target_frame_idx
                self.target_frame_idx = -1
                if cap is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)

            # Retrieve frame
            raw_frame = None
            if self.is_dicom and self.dicom_frames is not None:
                if current_frame_idx >= total_frames:
                    if self.loop:
                        current_frame_idx = 0
                    else:
                        self.paused = True
                        self.playback_finished.emit()
                        continue

                d_frame = self.dicom_frames[current_frame_idx]
                if d_frame.ndim == 2:
                    raw_frame = cv2.cvtColor(d_frame, cv2.COLOR_GRAY2BGR)
                elif d_frame.ndim == 3 and d_frame.shape[2] == 3:
                    raw_frame = cv2.cvtColor(d_frame, cv2.COLOR_RGB2BGR)
                else:
                    raw_frame = d_frame.copy()
                current_frame_idx += 1

            elif cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    if self.loop and isinstance(self.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        current_frame_idx = 0
                        continue
                    else:
                        self.paused = True
                        self.playback_finished.emit()
                        continue
                raw_frame = frame
                current_frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            if raw_frame is None:
                self.msleep(10)
                continue

            # Real-time processing
            t0 = time.perf_counter()
            anon_frame, mask = self.anonymizer.process_frame(
                raw_frame, margin_dilation=self.margin_dilation
            )
            proc_latency_ms = (time.perf_counter() - t0) * 1000.0

            # Send over OpenIGTLink to 3D Slicer if streaming is active
            if self.streamer.is_streaming:
                self.streamer.send_frame(anon_frame)

            # Compute effective display FPS
            now = time.perf_counter()
            effective_fps = 1.0 / max(now - prev_tick, 0.001)
            prev_tick = now

            self.frame_ready.emit(raw_frame, anon_frame, mask, effective_fps, proc_latency_ms)
            self.playback_position.emit(current_frame_idx, total_frames)

            # Pace playback to match source video FPS
            elapsed = time.perf_counter() - frame_start
            sleep_time = max(0.001, frame_duration - elapsed)
            time.sleep(sleep_time)

        if cap is not None:
            cap.release()

    def stop(self):
        self.running = False
        self.wait()


class RealtimeAnonymizerGUI(QtWidgets.QMainWindow):
    """Main Application Window."""

    def __init__(self, onnx_model_path: Optional[str] = None):
        super().__init__()
        self.setWindowTitle("ConeClean — Real-Time Ultrasound Anonymizer & 3D Slicer Bridge")
        self.resize(1240, 800)
        self.setMinimumSize(960, 640)
        self.setStyleSheet("""
            QMainWindow { background-color: #1a1a1a; }
            QLabel { color: #dcdcdc; font-size: 12px; }
            QPushButton { 
                background-color: #2b2b2b; 
                color: #ffffff; 
                border: 1px solid #3d3d3d; 
                padding: 5px 11px; 
                border-radius: 4px; 
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #383838; border-color: #007acc; }
            QPushButton:pressed { background-color: #007acc; }
            QSlider::groove:horizontal { height: 5px; background: #333333; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #007acc; border-radius: 2px; }
            QSlider::handle:horizontal { background: #ffffff; width: 12px; margin-top: -4px; margin-bottom: -4px; border-radius: 6px; }
            QComboBox { background-color: #2b2b2b; color: white; border: 1px solid #3d3d3d; padding: 4px 8px; border-radius: 4px; font-size: 12px; }
            QCheckBox { color: #dcdcdc; spacing: 6px; font-size: 12px; }
            QGroupBox { 
                color: #dcdcdc; 
                font-weight: bold; 
                font-size: 12px;
                border: 1px solid #333333; 
                border-radius: 5px; 
                margin-top: 6px; 
                padding: 10px 8px 8px 8px; 
                background-color: #202020;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding-left: 8px;
                padding-right: 8px;
                color: #4dabf7;
            }
            QStatusBar { color: #aaaaaa; background-color: #141414; font-size: 12px; }
        """)

        # Model Paths
        default_onnx = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "models", "ultrasound_fan_segmenter.onnx"
        )
        self.available_onnx = default_onnx if os.path.exists(default_onnx) else onnx_model_path

        # Core Engines (Default to Auto Adaptive Heuristic to match combo_engine index 0)
        self.anonymizer = RealtimeUltrasoundAnonymizer(onnx_model_path=None)
        self.streamer = OpenIGTLinkStreamer(port=18944, device_name="LiveUltrasoundAnonymized")
        self.worker: Optional[VideoProcessingWorker] = None

        # State
        self.view_mode = "Side-by-Side"
        self.show_contour = True
        self.current_source_path: Optional[str] = None
        self.current_frame_shape: Tuple[int, int] = (480, 640)

        # Calibration State: points stored as (x, y, label)
        self.calib_mode: Optional[str] = None  # None, "3POINT", "2POINT"
        self.calib_points: List[Tuple[int, int, str]] = []

        self.setup_ui()

    def setup_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # ----------------------------------------------------
        # 1. TOP HEADER & TOOLBAR (Row 1: File Actions & Slicer Stream)
        # ----------------------------------------------------
        top_row1 = QtWidgets.QHBoxLayout()
        top_row1.setSpacing(8)

        self.btn_open_file = QtWidgets.QPushButton("📁 Open Video")
        self.btn_open_file.clicked.connect(self.open_file_dialog)
        top_row1.addWidget(self.btn_open_file)

        self.btn_open_dicom = QtWidgets.QPushButton("🩺 Open DICOM")
        self.btn_open_dicom.clicked.connect(self.open_dicom_dialog)
        top_row1.addWidget(self.btn_open_dicom)

        self.btn_live_cam = QtWidgets.QPushButton("📹 Live Capture")
        self.btn_live_cam.clicked.connect(self.open_live_camera)
        top_row1.addWidget(self.btn_live_cam)

        self.btn_synth_demo = QtWidgets.QPushButton("✨ Demo Clip")
        self.btn_synth_demo.clicked.connect(self.load_synthetic_demo)
        top_row1.addWidget(self.btn_synth_demo)

        top_row1.addStretch()

        # 3D Slicer OpenIGTLink Stream Button (Compact, never overflows)
        self.btn_slicer_stream = QtWidgets.QPushButton("🌐 Stream to 3D Slicer")
        self.btn_slicer_stream.setStyleSheet("background-color: #1e3a5f; border-color: #007acc; font-weight: bold;")
        self.btn_slicer_stream.clicked.connect(self.toggle_slicer_stream)
        top_row1.addWidget(self.btn_slicer_stream)

        root_layout.addLayout(top_row1)

        # ----------------------------------------------------
        # 2. SUB-HEADER (Row 2: View Mode, Engine, and Timeline)
        # ----------------------------------------------------
        top_row2 = QtWidgets.QHBoxLayout()
        top_row2.setSpacing(8)

        # View Mode
        top_row2.addWidget(QtWidgets.QLabel("View:"))
        self.combo_view = QtWidgets.QComboBox()
        self.combo_view.addItems(["Side-by-Side", "Anonymized Only", "Binary Mask Only", "Raw Only"])
        self.combo_view.currentTextChanged.connect(self.change_view_mode)
        top_row2.addWidget(self.combo_view)

        # Engine Selector (Concise labels)
        top_row2.addWidget(QtWidgets.QLabel("Engine:"))
        self.combo_engine = QtWidgets.QComboBox()
        self.combo_engine.addItem("⚡ Auto Adaptive")
        if self.available_onnx:
            self.combo_engine.addItem("🧠 Deep Learning (ONNX)")
        self.combo_engine.currentIndexChanged.connect(self.on_engine_changed)
        top_row2.addWidget(self.combo_engine)

        top_row2.addSpacing(12)

        # Play / Pause Button
        self.btn_play_pause = QtWidgets.QPushButton("⏸ Pause")
        self.btn_play_pause.setFixedWidth(75)
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        top_row2.addWidget(self.btn_play_pause)

        # Timeline Scrubber
        self.slider_seek = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_seek.setRange(0, 100)
        self.slider_seek.sliderMoved.connect(self.on_seek_moved)
        top_row2.addWidget(self.slider_seek, stretch=1)

        self.label_time = QtWidgets.QLabel("0 / 0")
        self.label_time.setFixedWidth(80)
        self.label_time.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        top_row2.addWidget(self.label_time)

        root_layout.addLayout(top_row2)

        # ----------------------------------------------------
        # 3. MAIN VIEWPORT AREA (Side-by-side or isolated)
        # ----------------------------------------------------
        self.viewport_layout = QtWidgets.QHBoxLayout()
        self.viewport_layout.setSpacing(10)

        # Left / Raw Display (Interactive)
        self.container_raw = QtWidgets.QWidget()
        vbox_raw = QtWidgets.QVBoxLayout(self.container_raw)
        vbox_raw.setContentsMargins(0, 0, 0, 0)
        vbox_raw.setSpacing(4)
        self.title_raw = QtWidgets.QLabel("SOURCE STREAM (with PHI)")
        self.title_raw.setStyleSheet("font-weight: bold; color: #ff6b6b;")
        vbox_raw.addWidget(self.title_raw)

        self.label_raw = InteractiveImageLabel()
        self.label_raw.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label_raw.setStyleSheet("background-color: #0d0d0d; border: 1px solid #2d2d2d; border-radius: 4px;")
        self.label_raw.setMinimumSize(320, 240)
        self.label_raw.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.label_raw.point_clicked.connect(self.on_landmark_clicked)
        vbox_raw.addWidget(self.label_raw, stretch=1)
        self.viewport_layout.addWidget(self.container_raw, stretch=1)

        # Right / Anonymized Display
        self.container_anon = QtWidgets.QWidget()
        vbox_anon = QtWidgets.QVBoxLayout(self.container_anon)
        vbox_anon.setContentsMargins(0, 0, 0, 0)
        vbox_anon.setSpacing(4)
        self.title_anon = QtWidgets.QLabel("ANONYMIZED STREAM (De-Identified)")
        self.title_anon.setStyleSheet("font-weight: bold; color: #51cf66;")
        vbox_anon.addWidget(self.title_anon)

        self.label_anon = QtWidgets.QLabel()
        self.label_anon.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label_anon.setStyleSheet("background-color: #0d0d0d; border: 1px solid #2d2d2d; border-radius: 4px;")
        self.label_anon.setMinimumSize(320, 240)
        self.label_anon.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        vbox_anon.addWidget(self.label_anon, stretch=1)
        self.viewport_layout.addWidget(self.container_anon, stretch=1)

        root_layout.addLayout(self.viewport_layout, stretch=1)

        # ----------------------------------------------------
        # 4. BOTTOM CONTROL PANELS (Structured 3-Card Grid)
        # ----------------------------------------------------
        bottom_panel = QtWidgets.QHBoxLayout()
        bottom_panel.setSpacing(10)

        # Card 1: Fan Fine-Tuning & Filters
        group_tuning = QtWidgets.QGroupBox("🎛️ Fan Margins & Filters")
        layout_tuning = QtWidgets.QVBoxLayout(group_tuning)
        layout_tuning.setSpacing(6)

        margin_row = QtWidgets.QHBoxLayout()
        margin_row.addWidget(QtWidgets.QLabel("Margin:"))
        self.slider_margin = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_margin.setRange(-30, 30)
        self.slider_margin.setValue(0)
        self.slider_margin.valueChanged.connect(self.on_margin_changed)
        margin_row.addWidget(self.slider_margin, stretch=1)

        self.label_margin_val = QtWidgets.QLabel("+0 px")
        self.label_margin_val.setFixedWidth(40)
        margin_row.addWidget(self.label_margin_val)

        btn_reset_margin = QtWidgets.QPushButton("Reset")
        btn_reset_margin.setFixedWidth(52)
        btn_reset_margin.setStyleSheet("padding: 3px 6px;")
        btn_reset_margin.clicked.connect(lambda: self.slider_margin.setValue(0))
        margin_row.addWidget(btn_reset_margin)
        layout_tuning.addLayout(margin_row)

        filter_row = QtWidgets.QHBoxLayout()
        self.chk_contour = QtWidgets.QCheckBox("Show Boundary Overlay")
        self.chk_contour.setChecked(True)
        self.chk_contour.stateChanged.connect(lambda s: setattr(self, "show_contour", s == 2))
        filter_row.addWidget(self.chk_contour)

        self.chk_internal_text = QtWidgets.QCheckBox("Mask Internal Calipers")
        self.chk_internal_text.setChecked(False)
        self.chk_internal_text.stateChanged.connect(self.on_internal_text_toggle)
        filter_row.addWidget(self.chk_internal_text)
        layout_tuning.addLayout(filter_row)

        bottom_panel.addWidget(group_tuning, stretch=4)

        # Card 2: Manual Landmark Calibration
        group_calib = QtWidgets.QGroupBox("🎯 Manual Landmark Calibration")
        layout_calib = QtWidgets.QVBoxLayout(group_calib)
        layout_calib.setSpacing(6)

        calib_btn_row = QtWidgets.QHBoxLayout()
        self.btn_calib_3pt = QtWidgets.QPushButton("🎯 3-Point Fan")
        self.btn_calib_3pt.setToolTip("Click 3 points on Raw image: Apex, Left Arc Edge, Right Arc Edge.")
        self.btn_calib_3pt.clicked.connect(self.start_3pt_calibration)
        calib_btn_row.addWidget(self.btn_calib_3pt)

        self.btn_calib_box = QtWidgets.QPushButton("📦 Linear Box")
        self.btn_calib_box.setToolTip("Click Top-Left and Bottom-Right corners for linear probes.")
        self.btn_calib_box.clicked.connect(self.start_box_calibration)
        calib_btn_row.addWidget(self.btn_calib_box)

        self.btn_reset_calib = QtWidgets.QPushButton("🔄 Reset Auto")
        self.btn_reset_calib.setToolTip("Clear manual landmarks and resume automatic tracking.")
        self.btn_reset_calib.clicked.connect(self.reset_calibration)
        calib_btn_row.addWidget(self.btn_reset_calib)
        layout_calib.addLayout(calib_btn_row)

        self.label_calib_status = QtWidgets.QLabel("● Status: Auto Mode Active")
        self.label_calib_status.setStyleSheet("color: #51cf66; font-weight: bold;")
        self.label_calib_status.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout_calib.addWidget(self.label_calib_status)

        bottom_panel.addWidget(group_calib, stretch=4)

        # Card 3: Export & Save (Vertical Stack, Never Truncates)
        group_export = QtWidgets.QGroupBox("💾 Export Clean Data")
        layout_export = QtWidgets.QVBoxLayout(group_export)
        layout_export.setSpacing(6)

        self.btn_export_video = QtWidgets.QPushButton("💾 Export Video (.mp4)")
        self.btn_export_video.clicked.connect(self.export_anonymized_video)
        layout_export.addWidget(self.btn_export_video)

        self.btn_export_dicom = QtWidgets.QPushButton("🩺 Export DICOM (.dcm)")
        self.btn_export_dicom.clicked.connect(self.export_anonymized_dicom)
        layout_export.addWidget(self.btn_export_dicom)

        bottom_panel.addWidget(group_export, stretch=3)

        root_layout.addLayout(bottom_panel)

        # ----------------------------------------------------
        # 5. STATUS BAR
        # ----------------------------------------------------
        self.status_bar = QtWidgets.QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready. Load a video file, DICOM cine, or click 'Generate Demo Clip'.")

    # --- Actions & Slots ---

    def start_worker(self, source: Union[str, int]):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()

        self.worker = VideoProcessingWorker(self.anonymizer, self.streamer)
        self.worker.set_source(source)
        self.worker.set_margin_dilation(self.slider_margin.value())
        self.worker.frame_ready.connect(self.on_frame_ready)
        self.worker.playback_position.connect(self.on_playback_position)
        self.worker.playback_finished.connect(self.on_playback_finished)
        self.worker.start()

        self.btn_play_pause.setText("⏸ Pause")
        self.current_source_path = source if isinstance(source, str) else None

    def open_file_dialog(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Ultrasound Video Clip", "", "Videos (*.mp4 *.avi *.mov *.mkv *.dcm);;All Files (*)"
        )
        if file_path:
            self.status_bar.showMessage(f"Loaded: {os.path.basename(file_path)}")
            self.start_worker(file_path)

    def open_dicom_dialog(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Ultrasound DICOM Cine", "", "DICOM Files (*.dcm *.ima);;All Files (*)"
        )
        if file_path:
            self.status_bar.showMessage(f"Loaded DICOM: {os.path.basename(file_path)}")
            self.start_worker(file_path)

    def open_live_camera(self):
        self.status_bar.showMessage("Connecting to live video capture device (Index 0)...")
        self.start_worker(0)

    def load_synthetic_demo(self):
        demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_data_samples")
        os.makedirs(demo_dir, exist_ok=True)
        demo_path = os.path.join(demo_dir, "synthetic_ultrasound_clip.mp4")

        self.status_bar.showMessage("Generating synthetic ultrasound clip with burned-in PHI...")
        QtWidgets.QApplication.processEvents()
        generate_synthetic_video_clip(demo_path, num_frames=120)

        self.status_bar.showMessage(f"Playing synthetic demo: {demo_path}")
        self.start_worker(demo_path)

    def toggle_play_pause(self):
        if self.worker:
            self.worker.paused = not self.worker.paused
            self.btn_play_pause.setText("▶ Play" if self.worker.paused else "⏸ Pause")

    def on_seek_moved(self, frame_idx: int):
        if self.worker:
            self.worker.seek_to_frame(frame_idx)

    def on_margin_changed(self, val: int):
        self.label_margin_val.setText(f"{val:+d} px")
        if self.worker:
            self.worker.set_margin_dilation(val)

    def on_internal_text_toggle(self, state: int):
        self.anonymizer.mask_internal_text = (state == 2)
        self.anonymizer.reset()

    def change_view_mode(self, mode: str):
        self.view_mode = mode
        if mode == "Side-by-Side":
            self.container_raw.setVisible(True)
            self.container_anon.setVisible(True)
        elif mode in ("Anonymized Only", "Binary Mask Only"):
            self.container_raw.setVisible(False)
            self.container_anon.setVisible(True)
        elif mode == "Raw Only":
            self.container_raw.setVisible(True)
            self.container_anon.setVisible(False)

    def on_engine_changed(self, idx: int):
        if idx == 1 and self.available_onnx:
            self.anonymizer = RealtimeUltrasoundAnonymizer(
                onnx_model_path=self.available_onnx,
                mask_internal_text=self.chk_internal_text.isChecked(),
            )
            self.status_bar.showMessage(f"Engine: Deep Learning ONNX ({os.path.basename(self.available_onnx)})")
        else:
            self.anonymizer = RealtimeUltrasoundAnonymizer(
                onnx_model_path=None,
                mask_internal_text=self.chk_internal_text.isChecked(),
            )
            self.status_bar.showMessage("Engine: Auto Adaptive Heuristic (~0.1ms)")

        if self.worker:
            self.worker.anonymizer = self.anonymizer

    # --- Manual Landmark Calibration Implementation ---

    def start_3pt_calibration(self):
        self.calib_mode = "3POINT"
        self.calib_points = []
        self.label_raw.calibration_active = True
        self.label_raw.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
        self.label_calib_status.setText("● Click APEX (Point 1/3)")
        self.label_calib_status.setStyleSheet("color: #ffa94d; font-weight: bold;")
        self.status_bar.showMessage("Step 1 of 3: Click the top center (APEX) of the ultrasound transducer.")

    def start_box_calibration(self):
        self.calib_mode = "2POINT"
        self.calib_points = []
        self.label_raw.calibration_active = True
        self.label_raw.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
        self.label_calib_status.setText("● Click TOP-LEFT (Point 1/2)")
        self.label_calib_status.setStyleSheet("color: #ffa94d; font-weight: bold;")
        self.status_bar.showMessage("Step 1 of 2: Click the TOP-LEFT corner of the ultrasound box.")

    def reset_calibration(self):
        self.calib_mode = None
        self.calib_points = []
        self.label_raw.calibration_active = False
        self.label_raw.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        self.anonymizer.clear_manual_mask()
        self.label_calib_status.setText("● Status: Auto Mode Active")
        self.label_calib_status.setStyleSheet("color: #51cf66; font-weight: bold;")
        self.status_bar.showMessage("Returned to automatic AI/heuristic detection.")

    def on_landmark_clicked(self, x: int, y: int):
        if not self.calib_mode:
            return

        if self.calib_mode == "3POINT":
            if len(self.calib_points) == 0:
                self.calib_points.append((x, y, "Apex"))
                self.label_calib_status.setText("● Click LEFT Arc (Point 2/3)")
                self.status_bar.showMessage("Step 2 of 3: Click the bottom-left edge on the outer fan arc.")
            elif len(self.calib_points) == 1:
                self.calib_points.append((x, y, "Left Arc"))
                self.label_calib_status.setText("● Click RIGHT Arc (Point 3/3)")
                self.status_bar.showMessage("Step 3 of 3: Click the bottom-right edge on the outer fan arc.")
            elif len(self.calib_points) == 2:
                self.calib_points.append((x, y, "Right Arc"))
                apex = (self.calib_points[0][0], self.calib_points[0][1])
                pt_left = (self.calib_points[1][0], self.calib_points[1][1])
                pt_right = (self.calib_points[2][0], self.calib_points[2][1])
                mask = compute_sector_mask_3pt(self.current_frame_shape, apex, pt_left, pt_right)
                self.anonymizer.set_manual_mask(mask)
                self.label_raw.calibration_active = False
                self.label_raw.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
                self.calib_mode = None
                self.label_calib_status.setText("● Calibrated: 3-Point Fan Locked")
                self.label_calib_status.setStyleSheet("color: #4dabf7; font-weight: bold;")
                self.status_bar.showMessage("3-Point fan calibration locked! All frames now use this exact sector.")

        elif self.calib_mode == "2POINT":
            if len(self.calib_points) == 0:
                self.calib_points.append((x, y, "Top-Left"))
                self.label_calib_status.setText("● Click BOTTOM-RIGHT (Point 2/2)")
                self.status_bar.showMessage("Step 2 of 2: Click the bottom-right corner.")
            elif len(self.calib_points) == 1:
                self.calib_points.append((x, y, "Bottom-Right"))
                pt1 = (self.calib_points[0][0], self.calib_points[0][1])
                pt2 = (self.calib_points[1][0], self.calib_points[1][1])
                mask = compute_rectangular_mask(self.current_frame_shape, pt1, pt2)
                self.anonymizer.set_manual_mask(mask)
                self.label_raw.calibration_active = False
                self.label_raw.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
                self.calib_mode = None
                self.label_calib_status.setText("● Calibrated: Linear Box Locked")
                self.label_calib_status.setStyleSheet("color: #4dabf7; font-weight: bold;")
                self.status_bar.showMessage("Linear box calibration locked! All frames now use this exact box.")

    def toggle_slicer_stream(self):
        if not self.streamer.is_streaming:
            ok = self.streamer.start()
            if ok:
                self.btn_slicer_stream.setText("🔴 Stop Slicer Stream")
                self.btn_slicer_stream.setStyleSheet("background-color: #8b0000; border-color: #ff4d4d; font-weight: bold;")
                self.status_bar.showMessage("OpenIGTLink streaming active on port 18944. Connect 3D Slicer OpenIGTLinkIF.")
            else:
                self.status_bar.showMessage("Failed to start OpenIGTLink server.")
        else:
            self.streamer.stop()
            self.btn_slicer_stream.setText("🌐 Stream to 3D Slicer")
            self.btn_slicer_stream.setStyleSheet("background-color: #1e3a5f; border-color: #007acc; font-weight: bold;")
            self.status_bar.showMessage("OpenIGTLink streaming stopped.")

    def export_anonymized_video(self):
        if not self.current_source_path:
            QtWidgets.QMessageBox.warning(self, "No Source", "Please load a video clip or DICOM file first.")
            return

        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Anonymized Video", "anonymized_output.mp4", "MP4 Video (*.mp4)"
        )
        if not save_path:
            return

        self.status_bar.showMessage("Exporting anonymized video, please wait...")
        QtWidgets.QApplication.processEvents()

        anon_engine = RealtimeUltrasoundAnonymizer(
            onnx_model_path=self.anonymizer.onnx_model_path,
            mask_internal_text=self.anonymizer.mask_internal_text,
        )
        if self.anonymizer.manual_mask is not None:
            anon_engine.set_manual_mask(self.anonymizer.manual_mask)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        # Handle DICOM input export to MP4
        if self.worker and self.worker.is_dicom and self.worker.dicom_frames is not None:
            frames = self.worker.dicom_frames
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(save_path, fourcc, 30.0, (w, h))
            for i in range(len(frames)):
                f = frames[i]
                if f.ndim == 2:
                    f_bgr = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
                elif f.ndim == 3 and f.shape[2] == 3:
                    f_bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                else:
                    f_bgr = f
                anon, _ = anon_engine.process_frame(f_bgr, margin_dilation=self.slider_margin.value())
                writer.write(anon)
            writer.release()

        # Handle regular video file
        else:
            cap = cv2.VideoCapture(self.current_source_path)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                anon, _ = anon_engine.process_frame(frame, margin_dilation=self.slider_margin.value())
                writer.write(anon)

            cap.release()
            writer.release()

        self.status_bar.showMessage(f"Successfully exported: {save_path}")
        QtWidgets.QMessageBox.information(self, "Export Complete", f"Saved clean video to:\n{save_path}")

    def export_anonymized_dicom(self):
        if not self.worker or not self.worker.is_dicom:
            QtWidgets.QMessageBox.warning(self, "Not a DICOM", "Please load a DICOM cine file to use DICOM export.")
            return

        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save De-Identified DICOM", "anonymized_ultrasound.dcm", "DICOM Files (*.dcm)"
        )
        if not save_path:
            return

        self.status_bar.showMessage("De-identifying DICOM headers and pixels...")
        QtWidgets.QApplication.processEvents()

        try:
            self.anonymizer.deidentify_dicom(
                self.current_source_path,
                save_path,
                new_patient_id="ANON_US_STUDY",
                margin_dilation=self.slider_margin.value(),
            )
            self.status_bar.showMessage(f"Successfully saved de-identified DICOM: {save_path}")
            QtWidgets.QMessageBox.information(self, "DICOM De-identification Complete", f"Saved clean DICOM to:\n{save_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to de-identify DICOM: {e}")

    @QtCore.pyqtSlot(np.ndarray, np.ndarray, np.ndarray, float, float)
    def on_frame_ready(self, raw: np.ndarray, anon: np.ndarray, mask: np.ndarray, fps: float, latency: float):
        self.current_frame_shape = raw.shape[:2]
        self.label_raw.set_image_shape(self.current_frame_shape)

        # Update Status Bar Performance Metrics
        slicer_status = "Streaming (Port 18944)" if self.streamer.is_streaming else "Idle"
        self.status_bar.showMessage(
            f"FPS: {fps:.1f} | Latency: {latency:.2f} ms | Slicer OpenIGTLink: {slicer_status}"
        )

        raw_display = raw.copy()

        # Draw green fan boundary contour on raw image if enabled
        if self.show_contour and self.view_mode in ("Side-by-Side", "Raw Only"):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(raw_display, contours, -1, (0, 255, 0), 2)

        # Draw interactive calibration crosshairs with exact landmark names
        if len(self.calib_points) > 0:
            for idx, pt in enumerate(self.calib_points):
                px, py = pt[0], pt[1]
                lbl = pt[2] if len(pt) > 2 else f"P{idx+1}"
                cv2.drawMarker(raw_display, (px, py), (0, 165, 255), cv2.MARKER_CROSS, 16, 2)
                cv2.putText(
                    raw_display,
                    f"[{idx+1}] {lbl}",
                    (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    2,
                )

        # Render to Viewports
        if self.view_mode in ("Side-by-Side", "Raw Only"):
            self.label_raw.setPixmap(self.to_pixmap(raw_display, self.label_raw.size()))

        if self.view_mode == "Side-by-Side":
            self.label_anon.setPixmap(self.to_pixmap(anon, self.label_anon.size()))
        elif self.view_mode == "Anonymized Only":
            self.label_anon.setPixmap(self.to_pixmap(anon, self.label_anon.size()))
        elif self.view_mode == "Binary Mask Only":
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            self.label_anon.setPixmap(self.to_pixmap(mask_bgr, self.label_anon.size()))

    @QtCore.pyqtSlot(int, int)
    def on_playback_position(self, current: int, total: int):
        if total > 0:
            self.slider_seek.setMaximum(total)
            self.slider_seek.blockSignals(True)
            self.slider_seek.setValue(current)
            self.slider_seek.blockSignals(False)
            self.label_time.setText(f"{current} / {total}")
        else:
            self.label_time.setText(f"Frame {current}")

    @QtCore.pyqtSlot()
    def on_playback_finished(self):
        self.btn_play_pause.setText("▶ Play")

    def to_pixmap(self, cv_img: np.ndarray, target_size: QtCore.QSize) -> QtGui.QPixmap:
        h, w = cv_img.shape[:2]
        if cv_img.ndim == 2:
            qt_img = QtGui.QImage(cv_img.data, w, h, w, QtGui.QImage.Format.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            bytes_per_line = 3 * w
            qt_img = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qt_img)
        return pixmap.scaled(
            target_size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
        if self.streamer.is_streaming:
            self.streamer.stop()
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = RealtimeAnonymizerGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
