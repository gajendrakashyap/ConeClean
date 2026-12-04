# ConeClean — Real-Time Ultrasound Anonymizer & 3D Slicer Bridge

[![CI](https://github.com/gajendrakashyap/ConeClean/actions/workflows/ci.yml/badge.svg)](https://github.com/gajendrakashyap/ConeClean/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![3D Slicer](https://img.shields.io/badge/3D%20Slicer-OpenIGTLink%20%7C%20Module-green.svg)](https://slicer.org/)
[![MONAI WG-Ultrasound](https://img.shields.io/badge/Inspired%20by-Project--MONAI%2Fwg--ultrasound-teal.svg)](https://github.com/Project-MONAI/wg-ultrasound/tree/main/annotation_and_anonymization)

**ConeClean** is a real-time GUI, headless batch CLI, deep learning fan segmentation model, and **3D Slicer** integration for **ultrasound de-identification**, inspired by the [Project-MONAI/wg-ultrasound](https://github.com/Project-MONAI/wg-ultrasound/tree/main/annotation_and_anonymization) working group.

Ultrasound scanners burn Protected Health Information (PHI) — patient names, MRNs, institution logos, dates of birth, and machine telemetry — directly into the pixel matrix. This toolkit isolates the active acoustic sector (**fan / linear box**) and scrubs DICOM PS 3.15 metadata tags in real time (**>60 FPS**).

---

## ✨ Key Capabilities

- **⚡ Three Real-Time Fan Segmentation Modes:**
  1. **Auto Adaptive Heuristic (~0.1 ms/frame):** 4-corner background floor estimation, multi-threshold leakage prevention, morphological stroke removal, and convex hull fitting.
  2. **Deep Learning ONNX (`UltrasoundFanUNet`):** Pre-trained ~1.2M-parameter segmentation network exported to ONNX Runtime, with a fine-tuning script (`scripts/train_fan_segmenter.py`) for custom probes.
  3. **Manual Landmark Calibration:** Interactive **3-Point Sector** (Apex, Left Arc, Right Arc — matching the `SlicerUltrasound` convention) and **2-Point Linear Box** calibration directly on the raw stream.
- **🩺 Standards-Compliant DICOM Decoding & Sanitization:**
  - Automatically decodes `YBR_FULL_422`, `YBR_FULL`, `PALETTE COLOR`, `MONOCHROME1`, `MONOCHROME2`, and `RGB` pixel data (including JPEG/JPEG-LS/RLE compressed cine loops).
  - Scrubs identifying DICOM header tags and sets `PatientIdentityRemoved = YES` and `BurnedInAnnotation = NO` per DICOM PS 3.15.
- **🖥️ Interactive PyQt6 Operator GUI:**
  - Side-by-side **Source (with PHI)** vs. **Anonymized** viewports with green sector contour overlay.
  - Dynamic **Fan Margin** slider (`-30` to `+30 px`) and optional **Internal Caliper Text** suppression.
  - Supports `.mp4`/`.avi`/`.mov`, multi-frame `.dcm` cine loops, live USB/HDMI frame grabbers, and one-click synthetic demo generation.
- **🌐 3D Slicer Real-Time Integration:**
  - Built-in **OpenIGTLink** server (port `18944`) broadcasting sanitized frames to 3D Slicer's `OpenIGTLinkIF` module.
  - Native 3D Slicer Scripted Loadable Module (`slicer/SlicerRealtimeAnonymizer.py`).
- **📦 Headless Batch CLI (`core.cli`):**
  - Recursively anonymize entire folders of `.dcm` and `.mp4` studies for research datasets.

---

## 📁 Repository Structure

```text
.
├── core/
│   ├── anonymizer.py          # Adaptive heuristic, ONNX inference & DICOM PS 3.15 de-id
│   ├── cli.py                 # Headless batch CLI for DICOM and video folders
│   ├── geometry.py            # 3-Point sector fan & 2-Point rectangular mask math
│   ├── openigtl_streamer.py   # OpenIGTLink server for live 3D Slicer streaming
│   └── synthetic_data.py      # Synthetic ultrasound video & DICOM generator (no PHI)
├── gui/
│   └── app.py                 # PyQt6 real-time operator interface
├── models/
│   ├── fan_segmenter.py       # Lightweight UltrasoundFanUNet PyTorch architecture
│   ├── ultrasound_fan_segmenter.onnx  # Pre-trained ONNX weights
│   └── ultrasound_fan_segmenter.pth   # PyTorch checkpoint for fine-tuning
├── scripts/
│   └── train_fan_segmenter.py # Training & fine-tuning script with ONNX export
├── slicer/
│   └── SlicerRealtimeAnonymizer.py    # Native 3D Slicer Scripted Loadable Module
├── tests/                     # Unit, benchmark, CLI, OpenIGTLink & offscreen GUI tests
├── pyproject.toml
├── requirements.txt
└── run_gui.sh
```

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/gajendrakashyap/ConeClean.git
cd ConeClean
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or install as an editable package:

```bash
pip install -e ".[dev]"
# Optional: include PyTorch/ONNX for model fine-tuning
pip install -e ".[dl,dev]"
```

### 2. Launch the Real-Time GUI

```bash
./run_gui.sh
# or:
python3 -m gui.app
```

Quick walkthrough inside the GUI:
1. Click **✨ Demo Clip** (or **📁 Open Video** / **🩺 Open DICOM** / **📹 Live Capture**).
2. Choose an inference engine: **⚡ Auto Adaptive** or **🧠 Deep Learning (ONNX)**.
3. Optionally click **🎯 3-Point Fan** (click *Apex*, *Left Arc*, *Right Arc*) or **📦 Linear Box** on the source view to lock custom probe boundaries.
4. Adjust the **Margin** slider (`-30` to `+30 px`) or enable **Mask Internal Calipers**, then export `.mp4` or `.dcm`.

---

## 📦 Headless Batch CLI

Process a single file or recursively de-identify an entire folder of ultrasound DICOMs and videos:

```bash
# Anonymize a folder using the adaptive heuristic
python3 -m core.cli --input ./raw_studies --output ./clean_studies

# Anonymize using the ONNX deep learning model with -5 px margin erosion
python3 -m core.cli \
  --input ./raw_studies \
  --output ./clean_studies \
  --onnx models/ultrasound_fan_segmenter.onnx \
  --margin -5 \
  --mask-internal-text
```

---

## 🩺 3D Slicer Integration

### Option A: Live OpenIGTLink Streaming (Recommended)

1. In the GUI, click **🌐 Stream to 3D Slicer** (starts OpenIGTLink server on port `18944`).
2. Open **3D Slicer** and navigate to the **OpenIGTLinkIF** module.
3. Under **Connectors**, click **+ (Add)**:
   - **Type:** `Client`
   - **Hostname:** `localhost`
   - **Port:** `18944`
   - Check **Active**.
4. The de-identified video stream appears automatically as `LiveUltrasoundAnonymized` in Slicer's slice viewers.

### Option B: Native 3D Slicer Scripted Module

1. Open **3D Slicer** $\rightarrow$ **Edit** $\rightarrow$ **Application Settings** $\rightarrow$ **Modules**.
2. Add the `slicer/` directory from this repository to **Additional module paths** and restart Slicer.
3. Open **Ultrasound $\rightarrow$ Real-Time Ultrasound Anonymizer**, choose your input/output volume nodes, and click **Start Live Real-Time Anonymizer**.

---

## 🧠 Fine-Tuning the Deep Learning Model

You can fine-tune `UltrasoundFanUNet` on your institution's scanner layouts using pairs of ultrasound images (`images/`) and binary fan masks (`masks/`):

```bash
python3 scripts/train_fan_segmenter.py \
  --data_dir /path/to/your_dataset \
  --resume models/ultrasound_fan_segmenter.pth \
  --epochs 15 \
  --batch_size 8
```

This automatically updates `models/ultrasound_fan_segmenter.pth` and exports a new `models/ultrasound_fan_segmenter.onnx` ready for real-time inference.

---

## 🧪 Running Tests

```bash
QT_QPA_PLATFORM=offscreen pytest -v -s
```

---

## ⚠️ Clinical & Compliance Disclaimer

This software is provided for **research and educational use**. While it implements DICOM PS 3.15 header sanitization and acoustic fan pixel masking, **always visually inspect de-identified outputs** before publishing or sharing clinical datasets to ensure full compliance with HIPAA, GDPR, and your institutional IRB policies.

---

## 🙏 Acknowledgements & Citation

Inspired by and compatible with workflows from:
- [Project-MONAI / wg-ultrasound (Annotation & Anonymization)](https://github.com/Project-MONAI/wg-ultrasound/tree/main/annotation_and_anonymization)
- [SlicerUltrasound / AnonymizeUltrasound](https://github.com/SlicerUltrasound/SlicerUltrasound)
- [OpenIGTLink / pyigtl](https://openigtlink.org/)

If you use **ConeClean** in your research, please consider citing this repository and the MONAI Ultrasound Working Group:

```bibtex
@software{singh2026coneclean,
  author       = {Singh, Gajendra},
  title        = {ConeClean: Real-Time Ultrasound Anonymizer and 3D Slicer Bridge},
  year         = {2026},
  url          = {https://github.com/gajendrakashyap/ConeClean},
  version      = {v1.0.0}
}
```
