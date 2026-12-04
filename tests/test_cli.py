from pathlib import Path
import pydicom

from core.cli import main as cli_main
from core.synthetic_data import generate_synthetic_dicom_file, generate_synthetic_video_clip


def test_cli_batch_directory(tmp_path):
    in_dir = tmp_path / "raw_studies"
    out_dir = tmp_path / "anon_studies"
    in_dir.mkdir()

    generate_synthetic_video_clip(str(in_dir / "clip1.mp4"), num_frames=8, width=320, height=240)
    generate_synthetic_dicom_file(str(in_dir / "study1.dcm"), num_frames=5, width=320, height=240)

    exit_code = cli_main(["--input", str(in_dir), "--output", str(out_dir), "--patient-prefix", "BATCH_ANON"])
    assert exit_code == 0

    out_vid = out_dir / "clip1.mp4"
    out_dcm = out_dir / "study1.dcm"
    assert out_vid.exists()
    assert out_dcm.exists()

    ds = pydicom.dcmread(str(out_dcm))
    assert ds.PatientIdentityRemoved == "YES"
    assert ds.BurnedInAnnotation == "NO"
    assert ds.PatientID.startswith("BATCH_ANON_")
