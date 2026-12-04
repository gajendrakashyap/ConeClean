# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-12-04

### Initial Community Release — ConeClean

#### Real-Time Inference & De-Identification Engine (`core/`)
- Added `RealtimeUltrasoundAnonymizer` with 3 selectable modes:
  - **Auto Adaptive Heuristic** (~0.1 ms/frame): 4-corner background floor estimation, multi-threshold leakage prevention, morphological stroke removal, and convex hull fitting.
  - **Deep Learning ONNX** (`UltrasoundFanUNet` ~1.2M params): Pre-trained on multi-probe sector, phased-array, and linear geometries with largest-component cleanup.
  - **Manual Landmark Calibration** (`core/geometry.py`): 3-Point sector calibration (Apex, Left Arc, Right Arc) and 2-Point linear rectangular calibration.
- Added DICOM PS 3.3 / PS 3.15 compliant decoding (`YBR_FULL_422`, `YBR_FULL`, `PALETTE COLOR`, `MONOCHROME1`) and header sanitization (`PatientIdentityRemoved = YES`, `BurnedInAnnotation = NO`).
- Added `core/cli.py` for headless batch de-identification of DICOM and video directories.
- Added `core/synthetic_data.py` to generate synthetic ultrasound cine loops and DICOMs with burned-in synthetic PHI.

#### Interactive GUI & 3D Slicer Bridge (`gui/`, `slicer/`)
- Built PyQt6 real-time GUI (`gui/app.py`) with responsive 2-row header and 3-card bottom controls.
- Added side-by-side Source vs. De-Identified viewports, green boundary overlay, margin slider (-30 to +30 px), internal caliper suppression, and MP4/DICOM export.
- Added OpenIGTLink server (`core/openigtl_streamer.py`, port `18944`) for live streaming into 3D Slicer `OpenIGTLinkIF`.
- Added native 3D Slicer Scripted Loadable Module (`slicer/SlicerRealtimeAnonymizer.py`).

#### Training & Quality Assurance (`scripts/`, `tests/`)
- Added `scripts/train_fan_segmenter.py` for training and site-specific fine-tuning with automatic `.pth` and `.onnx` export.
- Added automated test suite (`tests/`) covering fan masking, latency benchmarks, DICOM roundtrip, CLI batch mode, OpenIGTLink lifecycle, and offscreen PyQt6 GUI.
