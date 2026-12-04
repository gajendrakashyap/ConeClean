"""
Headless Batch CLI for Real-Time Ultrasound De-Identification.
Supports single files or recursive directories of DICOM (.dcm) and video (.mp4, .avi, .mov, .mkv) clips.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional
import cv2

try:
    import pydicom
except ImportError:
    pydicom = None

from core.anonymizer import RealtimeUltrasoundAnonymizer


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
DICOM_EXTENSIONS = {".dcm", ".ima"}


def is_dicom_file(path: Path) -> bool:
    if path.suffix.lower() in DICOM_EXTENSIONS:
        return True
    if pydicom is not None and path.suffix == "":
        try:
            return bool(pydicom.misc.is_dicom(str(path)))
        except Exception:
            return False
    return False


def deidentify_video_file(
    input_path: Path,
    output_path: Path,
    anonymizer: RealtimeUltrasoundAnonymizer,
    margin: int = 0,
) -> bool:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[CLI] Failed to open video: {input_path}", file=sys.stderr)
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    anonymizer.reset()
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        anon, _ = anonymizer.process_frame(frame, margin_dilation=margin)
        writer.write(anon)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[CLI] Anonymized video ({frame_idx} frames): {input_path} -> {output_path}")
    return True


def run_batch(
    input_path: Path,
    output_path: Path,
    onnx_model: Optional[str] = None,
    margin: int = 0,
    mask_internal_text: bool = False,
    patient_prefix: str = "ANON_US",
) -> int:
    anonymizer = RealtimeUltrasoundAnonymizer(
        onnx_model_path=onnx_model,
        mask_internal_text=mask_internal_text,
    )

    if input_path.is_file():
        if is_dicom_file(input_path):
            out_file = output_path if output_path.suffix else output_path / f"{input_path.stem}_anon.dcm"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            anonymizer.deidentify_dicom(
                str(input_path),
                str(out_file),
                new_patient_id=f"{patient_prefix}_001",
                margin_dilation=margin,
            )
            print(f"[CLI] Anonymized DICOM: {input_path} -> {out_file}")
            return 1
        elif input_path.suffix.lower() in VIDEO_EXTENSIONS:
            out_file = output_path if output_path.suffix else output_path / f"{input_path.stem}_anon.mp4"
            return 1 if deidentify_video_file(input_path, out_file, anonymizer, margin=margin) else 0
        else:
            print(f"[CLI] Unsupported file format: {input_path}", file=sys.stderr)
            return 0

    if not input_path.is_dir():
        print(f"[CLI] Input path does not exist: {input_path}", file=sys.stderr)
        return 0

    processed = 0
    counter = 1
    for item in sorted(input_path.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(input_path)
        if is_dicom_file(item):
            out_file = (output_path / rel).with_suffix(".dcm")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            anonymizer.deidentify_dicom(
                str(item),
                str(out_file),
                new_patient_id=f"{patient_prefix}_{counter:04d}",
                margin_dilation=margin,
            )
            print(f"[CLI] Anonymized DICOM: {item} -> {out_file}")
            processed += 1
            counter += 1
        elif item.suffix.lower() in VIDEO_EXTENSIONS:
            out_file = (output_path / rel).with_suffix(".mp4")
            if deidentify_video_file(item, out_file, anonymizer, margin=margin):
                processed += 1
                counter += 1

    return processed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Headless Batch Ultrasound De-Identification CLI (DICOM & Video)."
    )
    parser.add_argument("-i", "--input", required=True, help="Input file or directory")
    parser.add_argument("-o", "--output", required=True, help="Output file or directory")
    parser.add_argument("--onnx", default=None, help="Optional path to ONNX fan segmentation model")
    parser.add_argument("--margin", type=int, default=0, help="Fan margin dilation/erosion in pixels")
    parser.add_argument(
        "--mask-internal-text",
        action="store_true",
        help="Suppress high-contrast internal caliper text inside the acoustic fan",
    )
    parser.add_argument("--patient-prefix", default="ANON_US", help="Prefix for anonymized PatientID")

    args = parser.parse_args(argv)
    count = run_batch(
        input_path=Path(args.input),
        output_path=Path(args.output),
        onnx_model=args.onnx,
        margin=args.margin,
        mask_internal_text=args.mask_internal_text,
        patient_prefix=args.patient_prefix,
    )
    print(f"[CLI] Completed. Total files processed: {count}")
    return 0 if count > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
