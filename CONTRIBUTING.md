# Contributing to ConeClean

We welcome contributions from the medical imaging, MONAI, and 3D Slicer communities!

## Strict Privacy Rule (No PHI!)

**NEVER commit real patient DICOM files, clinical ultrasound videos, or screenshots containing real Protected Health Information (PHI) to this repository, Pull Requests, or GitHub Issues.**

* Use `core.synthetic_data` (`generate_synthetic_video_clip`, `generate_synthetic_dicom_file`) or the MONAI `wg-ultrasound` synthetic PHI benchmark datasets for all tests and bug reports.
* Local clinical test directories such as `test_data/` and `data/` are excluded via `.gitignore`.

## Development Setup

```bash
git clone https://github.com/gajendrakashyap/ConeClean.git
cd ConeClean
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dl]"
```

## Running Tests

Before opening a pull request, ensure the entire test suite passes:

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

## Areas Where Contributions Are Welcome

1. **Pre-trained Ultrasound Fan Models:** ONNX weights fine-tuned on diverse vendor layouts (GE, Philips, Siemens, Mindray, Butterfly, Sonosite) and probe presets (split-screen, Doppler, M-mode).
2. **OCR / Internal Caliper Masking:** Lightweight real-time text detectors to suppress measurement annotations inside the acoustic sector.
3. **3D Slicer Integration:** Support for `SlicerIGT` Sequence Browser recording and `SlicerUltrasound` metadata schemas.
4. **DICOM PS 3.15 Profiles:** Extended tag scrubbing profiles for institutional IRB/HIPAA/GDPR workflows.

## Pull Request Checklist

- [ ] Code is modular and well-documented with docstrings.
- [ ] New features include unit tests in `tests/`.
- [ ] All tests pass with `QT_QPA_PLATFORM=offscreen pytest -v`.
- [ ] No clinical data or PHI is included in commits or screenshots.
