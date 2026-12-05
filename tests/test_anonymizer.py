import os
import time
import cv2
import numpy as np
import pytest

from core.anonymizer import RealtimeUltrasoundAnonymizer
from core.synthetic_data import (
    generate_synthetic_ultrasound_frame,
    generate_synthetic_video_clip,
    generate_synthetic_dicom_file,
)


def test_synthetic_frame_generation():
    frame, mask = generate_synthetic_ultrasound_frame(frame_idx=0, width=640, height=480)
    assert frame.shape == (480, 640, 3)
    assert mask.shape == (480, 640)
    assert np.count_nonzero(mask) > 0
    # Patient name burned-in in upper region should have non-zero pixels
    assert np.mean(frame[10:40, 10:200]) > 0


def test_anonymizer_heuristic_fan_masking():
    engine = RealtimeUltrasoundAnonymizer()
    frame, gt_mask = generate_synthetic_ultrasound_frame(frame_idx=0)

    anon_frame, computed_mask = engine.process_frame(frame)

    assert anon_frame.shape == frame.shape
    assert computed_mask.shape == gt_mask.shape

    # Check that patient text region in top-left is zeroed out in anonymized frame
    # Patient text is around (y: 10..40, x: 10..200)
    text_region = anon_frame[10:40, 10:200]
    assert np.count_nonzero(text_region) == 0, "Patient text region was not blacked out!"

    # Check that active fan center is preserved
    center_y, center_x = 240, 320
    assert np.count_nonzero(anon_frame[center_y - 20 : center_y + 20, center_x - 20 : center_x + 20]) > 0


def test_anonymizer_performance_latency():
    engine = RealtimeUltrasoundAnonymizer(update_interval=30)
    frame, _ = generate_synthetic_ultrasound_frame(frame_idx=0)

    # Warmup
    engine.process_frame(frame)

    latencies = []
    for i in range(100):
        t0 = time.perf_counter()
        engine.process_frame(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)

    print(f"\n[Performance Benchmark] Average latency: {avg_latency:.3f} ms | P95: {p95_latency:.3f} ms")
    # Real-time requirement: must be well under 16.6ms (60 FPS)
    assert avg_latency < 5.0, f"Average latency too high: {avg_latency:.2f} ms"


def test_margin_dilation():
    engine = RealtimeUltrasoundAnonymizer()
    frame, _ = generate_synthetic_ultrasound_frame(frame_idx=0)

    _, mask_normal = engine.process_frame(frame, margin_dilation=0, force_recompute=True)
    _, mask_dilated = engine.process_frame(frame, margin_dilation=10, force_recompute=True)
    _, mask_eroded = engine.process_frame(frame, margin_dilation=-10, force_recompute=True)

    count_normal = np.count_nonzero(mask_normal)
    count_dilated = np.count_nonzero(mask_dilated)
    count_eroded = np.count_nonzero(mask_eroded)

    assert count_dilated > count_normal, "Dilated mask should cover more pixels."
    assert count_eroded < count_normal, "Eroded mask should cover fewer pixels."


def test_synthetic_video_and_dicom_roundtrip(tmp_path):
    # Test MP4 creation
    video_path = str(tmp_path / "test_cine.mp4")
    generate_synthetic_video_clip(video_path, num_frames=15, width=320, height=240, fps=15)
    assert os.path.exists(video_path)

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 15
    cap.release()

    # Test DICOM creation and De-identification
    dicom_in = str(tmp_path / "test_raw.dcm")
    dicom_out = str(tmp_path / "test_anon.dcm")

    generate_synthetic_dicom_file(dicom_in, num_frames=10, width=320, height=240)
    assert os.path.exists(dicom_in)

    engine = RealtimeUltrasoundAnonymizer()
    success = engine.deidentify_dicom(
        dicom_in,
        dicom_out,
        new_patient_id="ANON_TEST_999",
    )
    assert success
    assert os.path.exists(dicom_out)

    import pydicom
    ds = pydicom.dcmread(dicom_out)
    assert ds.PatientID == "ANON_TEST_999"
    assert ds.PatientIdentityRemoved == "YES"
    assert ds.InstitutionName == ""
    # Verify pixels are de-identified
    pixel_arr = ds.pixel_array
    # In top-left margin (y: 5..20, x: 5..60), burned-in text must be erased
    assert np.count_nonzero(pixel_arr[0, 5:20, 5:60]) == 0


def test_real_clinical_dicom_deidentification(tmp_path):
    # Test sample DICOM file if present in test_data_samples
    candidates = [
        "test_data_samples/IM_0002.dcm",
        "test_data_samples/IM_0002",
        "test_data/IM_0002.dcm",
        "test_data/IM_0002",
    ]
    dcm_path = None
    for c in candidates:
        if os.path.exists(c):
            dcm_path = c
            break

    if dcm_path is None:
        pytest.skip("Sample DICOM file not found in test_data_samples.")

    out_path = str(tmp_path / "clinical_anon.dcm")
    engine = RealtimeUltrasoundAnonymizer()
    ok = engine.deidentify_dicom(dcm_path, out_path, new_patient_id="CLINICAL_ANON_001")
    assert ok is True
    assert os.path.exists(out_path)

    import pydicom
    ds_raw = pydicom.dcmread(dcm_path)
    ds_anon = pydicom.dcmread(out_path)

    assert ds_anon.PatientID == "CLINICAL_ANON_001"
    assert ds_anon.PatientName == "Anonymized^CLINICAL_ANON_001"
    assert ds_anon.PatientIdentityRemoved == "YES"

    raw_pixels = ds_raw.pixel_array
    anon_pixels = ds_anon.pixel_array

    # Top banner rows in raw image have burned-in patient name / hospital
    # In anonymized output, top banner should have ZERO non-black pixels
    raw_top_text_nonzeros = np.count_nonzero(raw_pixels[0, :100, :])
    anon_top_text_nonzeros = np.count_nonzero(anon_pixels[0, :100, :])

    assert raw_top_text_nonzeros > 1000, "Raw DICOM top banner was expected to have text."
    assert anon_top_text_nonzeros == 0, f"Anonymized DICOM still has text non-zeros in top banner: {anon_top_text_nonzeros}"


def test_manual_3pt_fan_geometry():
    from core.geometry import compute_rectangular_mask, compute_sector_mask_3pt

    shape = (480, 640)
    apex = (320, 50)
    pt_left = (120, 420)
    pt_right = (520, 420)

    mask = compute_sector_mask_3pt(shape, apex, pt_left, pt_right)
    assert mask.shape == shape
    assert np.count_nonzero(mask) > 0

    # Apex itself should be within the fan
    # Top corners should be 0 (masked out)
    assert mask[10, 10] == 0
    assert mask[10, 630] == 0
    # Center tissue area should be 255
    assert mask[250, 320] == 255

    # Test linear rectangular mask
    box_mask = compute_rectangular_mask(shape, (100, 80), (540, 400))
    assert box_mask[0, 0] == 0
    assert box_mask[200, 300] == 255


def test_manual_mask_override():
    engine = RealtimeUltrasoundAnonymizer()
    frame, _ = generate_synthetic_ultrasound_frame(0)

    # Define custom manual mask (circle in center)
    custom_mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.circle(custom_mask, (320, 240), 100, 255, -1)

    engine.set_manual_mask(custom_mask)
    anon, active_mask = engine.process_frame(frame)

    assert np.array_equal(active_mask, custom_mask)

    # Clear manual mask
    engine.clear_manual_mask()
    anon_auto, auto_mask = engine.process_frame(frame)
    assert not np.array_equal(auto_mask, custom_mask)


def test_onnx_model_inference():
    onnx_path = "models/ultrasound_fan_segmenter.onnx"
    if not os.path.exists(onnx_path):
        pytest.skip("ONNX model file not found.")

    engine = RealtimeUltrasoundAnonymizer(onnx_model_path=onnx_path)
    frame, _ = generate_synthetic_ultrasound_frame(0)

    anon, mask = engine.process_frame(frame)
    assert anon.shape == frame.shape
    assert mask.shape == frame.shape[:2]
    assert np.count_nonzero(mask) > 0
