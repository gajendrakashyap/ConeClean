"""
OpenIGTLink Real-Time Bridge for 3D Slicer.
Enables broadcasting real-time anonymized ultrasound frames into 3D Slicer's
OpenIGTLinkIF module or any OpenIGTLink-compatible medical navigation software.
"""

import threading
import time
from typing import Optional
import cv2
import numpy as np

try:
    import pyigtl
except ImportError:
    pyigtl = None


class OpenIGTLinkStreamer:
    """
    Manages an OpenIGTLink server that transmits real-time video frames to 3D Slicer.
    """

    def __init__(self, port: int = 18944, device_name: str = "LiveUltrasoundAnonymized"):
        self.port = port
        self.device_name = device_name
        self.server: Optional[pyigtl.OpenIGTLinkServer] = None
        self.is_streaming = False
        self._lock = threading.Lock()

    def start(self) -> bool:
        """Start OpenIGTLink server on specified port."""
        if pyigtl is None:
            print("[OpenIGTLinkStreamer] pyigtl library not available.")
            return False

        with self._lock:
            if self.is_streaming:
                return True
            try:
                self.server = pyigtl.OpenIGTLinkServer(port=self.port)
                self.is_streaming = True
                print(f"[OpenIGTLinkStreamer] Server started on port {self.port}. Waiting for 3D Slicer client...")
                return True
            except Exception as e:
                print(f"[OpenIGTLinkStreamer] Failed to start server: {e}")
                self.is_streaming = False
                return False

    def send_frame(self, frame_bgr: np.ndarray) -> bool:
        """
        Sends a single frame to connected 3D Slicer clients.
        Converts BGR to RGB / Gray as required by OpenIGTLink.
        """
        if not self.is_streaming or self.server is None:
            return False

        try:
            # 3D Slicer expects image data in (H, W, Channels) or 2D (H, W)
            if frame_bgr.ndim == 3:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame_bgr

            # pyigtl ImageMessage accepts (H, W, C) numpy array
            message = pyigtl.ImageMessage(frame_rgb, device_name=self.device_name)
            self.server.send_message(message, wait=False)
            return True
        except Exception as e:
            # Drop frames gracefully if connection hiccups
            return False

    def stop(self):
        """Stop OpenIGTLink server."""
        with self._lock:
            if self.server is not None:
                try:
                    self.server.close()
                except Exception:
                    pass
                self.server = None
            self.is_streaming = False
            print("[OpenIGTLinkStreamer] Server stopped.")
