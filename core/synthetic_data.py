"""
Synthetic Ultrasound Video & DICOM Generator for Testing and Validation.
Generates realistic ultrasound frames with:
- Active curved/sector fan containing speckle noise and pulsating vessel/organ structures.
- Burned-in Protected Health Information (PHI) in margins and banners.
- Telemetry, depth markers, and internal calipers.
"""

import os
from typing import Tuple
import cv2
import numpy as np

try:
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
except ImportError:
    pydicom = None


def generate_synthetic_ultrasound_frame(
    frame_idx: int = 0,
    width: int = 640,
    height: int = 480,
    include_internal_caliper: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a single synthetic ultrasound frame.
    Returns:
        frame_bgr: Synthetic ultrasound frame with burned-in PHI and sector.
        ground_truth_fan_mask: Binary mask of the true acoustic sector.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    fan_mask = np.zeros((height, width), dtype=np.uint8)

    # 1. Define Acoustic Sector (Convex Probe Fan)
    center = (width // 2, int(height * 0.15))
    radius_inner = int(height * 0.1)
    radius_outer = int(height * 0.75)
    start_angle = 50   # degrees
    end_angle = 130    # degrees

    # Draw outer sector
    cv2.ellipse(
        fan_mask,
        center,
        (radius_outer, radius_outer),
        0,
        start_angle,
        end_angle,
        255,
        thickness=-1,
    )
    # Erase inner dead zone
    cv2.ellipse(
        fan_mask,
        center,
        (radius_inner, radius_inner),
        0,
        start_angle - 2,
        end_angle + 2,
        0,
        thickness=-1,
    )

    # 2. Add Rayleigh/Speckle Noise inside the acoustic fan
    speckle = np.random.gamma(shape=2.5, scale=25.0, size=(height, width)).astype(np.uint8)
    speckle = cv2.GaussianBlur(speckle, (3, 3), 0)

    # 3. Add Simulated Pulsating Anatomical Structure (e.g. vessel or heart chamber)
    pulse = np.sin(frame_idx * 0.2) * 8.0
    vessel_center = (width // 2 + 15, int(height * 0.50))
    vessel_axes = (int(45 + pulse), int(35 + pulse * 0.7))
    cv2.ellipse(speckle, vessel_center, vessel_axes, 20, 0, 360, 20, thickness=-1)

    # Blend speckle into frame inside fan mask
    for ch in range(3):
        img[:, :, ch] = np.where(fan_mask == 255, speckle, 0)

    # 4. Burn-in Clinical Header / Protected Health Information (PHI)
    scale_x = width / 640.0
    scale_y = height / 480.0
    font_scale = max(0.28, 0.50 * min(scale_x, scale_y))

    header_color = (255, 255, 255)
    cv2.putText(img, "PATIENT: DOE^JANE", (int(15 * scale_x), int(25 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, header_color, 1)
    cv2.putText(img, "MRN: 98410294", (int(240 * scale_x), int(25 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, header_color, 1)
    cv2.putText(img, "DOB: 1978-04-12", (int(430 * scale_x), int(25 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, header_color, 1)

    cv2.putText(img, "HOSPITAL: METROPOLITAN MED CENTER", (int(15 * scale_x), int(50 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (200, 200, 200), 1)
    cv2.putText(img, "DATE: 2026-11-16  14:32:05", (int(400 * scale_x), int(50 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (200, 200, 200), 1)

    # 5. Burn-in Machine Telemetry around margins
    telemetry_color = (220, 220, 100)
    cv2.putText(img, "PROBE: C5-1 ABD", (int(15 * scale_x), int(80 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, telemetry_color, 1)
    cv2.putText(img, "DEPTH: 16.0cm", (int(15 * scale_x), int(105 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, telemetry_color, 1)
    cv2.putText(img, "GAIN: 54 dB", (int(15 * scale_x), int(130 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, telemetry_color, 1)
    cv2.putText(img, "MI: 1.1  TIS: 0.3", (int(15 * scale_x), int(155 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, telemetry_color, 1)
    cv2.putText(img, "FPS: 30", (int(15 * scale_x), int(180 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, telemetry_color, 1)

    # Side depth scale ticks on right
    tick_start = int(height * 0.25)
    tick_end = int(height * 0.85)
    step = max(12, int(25 * scale_y))
    for tick_y in range(tick_start, tick_end, step):
        cv2.line(img, (width - int(25 * scale_x), tick_y), (width - int(15 * scale_x), tick_y), (180, 180, 180), 1)

    # 6. Optional Internal Caliper Measurement inside the active fan
    if include_internal_caliper:
        p1 = (width // 2 - int(25 * scale_x), int(height * 0.48))
        p2 = (width // 2 + int(35 * scale_x), int(height * 0.54))
        cv2.line(img, p1, p2, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(img, p1, (255, 255, 0), cv2.MARKER_CROSS, 8, 1)
        cv2.drawMarker(img, p2, (255, 255, 0), cv2.MARKER_CROSS, 8, 1)
        cv2.putText(img, "DIST: 3.42cm", (p1[0] - int(20 * scale_x), p1[1] - int(8 * scale_y)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.75, (255, 255, 0), 1)

    return img, fan_mask


def generate_synthetic_video_clip(
    output_path: str,
    num_frames: int = 90,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> str:
    """
    Creates an MP4 ultrasound video clip with realistic motion and burned-in text.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for i in range(num_frames):
        frame, _ = generate_synthetic_ultrasound_frame(i, width, height)
        out.write(frame)

    out.release()
    return output_path


def generate_synthetic_dicom_file(
    output_path: str,
    num_frames: int = 30,
    width: int = 640,
    height: int = 480,
) -> str:
    """
    Creates a multi-frame DICOM ultrasound cine file with metadata header tags.
    """
    if pydicom is None:
        raise ImportError("pydicom required to generate synthetic DICOM.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    frames = []
    for i in range(num_frames):
        frame_bgr, _ = generate_synthetic_ultrasound_frame(i, width, height)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    frames_arr = np.array(frames, dtype=np.uint8)

    # Create DICOM Dataset
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(output_path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.Modality = "US"
    ds.PatientName = "Doe^Jane^Synthetic"
    ds.PatientID = "SYNTH_US_12345"
    ds.PatientBirthDate = "19780412"
    ds.PatientSex = "F"
    ds.InstitutionName = "Metropolitan Medical Center"
    ds.StudyDescription = "Abdominal Ultrasound Cine"
    ds.SeriesDescription = "Curvilinear Fan Cine"
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID

    ds.NumberOfFrames = num_frames
    ds.Rows = height
    ds.Columns = width
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PixelRepresentation = 0
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PlanarConfiguration = 0
    ds.PixelData = frames_arr.tobytes()

    ds.save_as(output_path)
    return output_path
