"""
Training & Fine-Tuning Pipeline for Deep Learning Ultrasound Fan Segmenter.
Supports:
- Built-in multi-probe synthetic generator (phased array, curvilinear sector, linear box).
- Fine-tuning on custom clinical datasets via --data_dir (with images/ and masks/ subfolders).
- Automatic export to PyTorch (.pth) and ONNX (.onnx) with sigmoid probability output.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.synthetic_data import generate_synthetic_ultrasound_frame
from models.fan_segmenter import UltrasoundFanUNet


def generate_diverse_ultrasound_sample(idx: int, width: int = 640, height: int = 480) -> Tuple[np.ndarray, np.ndarray]:
    """Generates diverse sector, phased-array, and linear ultrasound frames with burned-in PHI."""
    rng = np.random.default_rng(seed=idx + 1000)

    # 25% of samples use the default reference geometry, 75% use randomized probe geometries
    if idx % 4 == 0:
        return generate_synthetic_ultrasound_frame(frame_idx=idx, width=width, height=height)

    img = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    probe_type = idx % 3  # 0/1 = sector/curvilinear, 2 = linear
    if probe_type in (0, 1):
        cx = int(width * rng.uniform(0.42, 0.58))
        cy = int(height * rng.uniform(0.05, 0.22))
        half_angle = rng.uniform(25.0, 48.0)
        r_outer = int(height * rng.uniform(0.60, 0.85))
        r_inner = int(r_outer * rng.uniform(0.03, 0.16)) if probe_type == 0 else 0

        cv2.ellipse(mask, (cx, cy), (r_outer, r_outer), 0, 90 - half_angle, 90 + half_angle, 255, -1)
        if r_inner > 4:
            cv2.ellipse(mask, (cx, cy), (r_inner, r_inner), 0, 88 - half_angle, 92 + half_angle, 0, -1)
    else:
        x1 = int(width * rng.uniform(0.12, 0.25))
        x2 = int(width * rng.uniform(0.75, 0.88))
        y1 = int(height * rng.uniform(0.12, 0.22))
        y2 = int(height * rng.uniform(0.75, 0.90))
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    speckle = rng.gamma(shape=2.2, scale=rng.uniform(18.0, 32.0), size=(height, width)).astype(np.uint8)
    speckle = cv2.GaussianBlur(speckle, (3, 3), 0)
    for ch in range(3):
        img[:, :, ch] = np.where(mask == 255, speckle, 0)

    # Burn in synthetic text headers around edges
    cv2.putText(img, f"PATIENT: TEST^{idx:03d}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, f"MI {rng.uniform(0.5, 1.4):.1f}  TIS 0.3", (width - 170, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    cv2.putText(img, f"DEPTH {rng.integers(8, 22)}cm", (12, int(height * 0.30)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 120), 1)
    cv2.putText(img, "--- bpm", (width - 100, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    return img, mask


class UltrasoundDataset(Dataset):
    """Dataset providing RGB ultrasound images and binary fan masks."""

    def __init__(
        self,
        num_synthetic: int = 240,
        img_size: Tuple[int, int] = (256, 256),
        data_dir: Optional[str] = None,
    ):
        self.num_synthetic = num_synthetic
        self.img_size = img_size
        self.custom_pairs: List[Tuple[Path, Path]] = []

        if data_dir:
            img_dir = Path(data_dir) / "images"
            mask_dir = Path(data_dir) / "masks"
            if img_dir.is_dir() and mask_dir.is_dir():
                for img_p in sorted(img_dir.iterdir()):
                    if img_p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                        mask_p = mask_dir / img_p.name
                        if not mask_p.exists():
                            mask_p = mask_dir / f"{img_p.stem}.png"
                        if mask_p.exists():
                            self.custom_pairs.append((img_p, mask_p))
                print(f"[Dataset] Loaded {len(self.custom_pairs)} custom image/mask pairs from {data_dir}")

    def __len__(self):
        return self.num_synthetic + len(self.custom_pairs)

    def __getitem__(self, idx):
        if idx < len(self.custom_pairs):
            img_p, mask_p = self.custom_pairs[idx]
            frame_bgr = cv2.imread(str(img_p))
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        else:
            frame_bgr, mask = generate_diverse_ultrasound_sample(idx - len(self.custom_pairs))

        frame_resized = cv2.resize(frame_bgr, self.img_size)
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        mask_resized = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)

        img_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
        mask_tensor = (torch.from_numpy(mask_resized).unsqueeze(0).float() > 127.0).float()

        return img_tensor, mask_tensor


class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets, smooth=1.0):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - (2.0 * intersection + smooth) / (union + smooth)
        return bce_loss + dice_loss.mean()


class SigmoidExportWrapper(nn.Module):
    """Wraps UltrasoundFanUNet with sigmoid so ONNX outputs probabilities in [0, 1]."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))


def train_and_export(
    output_dir: str = "models",
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1e-3,
    img_size: tuple = (256, 256),
    data_dir: Optional[str] = None,
    resume_weights: Optional[str] = None,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[Train] Using device: {device}")

    dataset = UltrasoundDataset(num_synthetic=240, img_size=img_size, data_dir=data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = UltrasoundFanUNet(in_channels=3, out_channels=1).to(device)
    if resume_weights and os.path.exists(resume_weights):
        model.load_state_dict(torch.load(resume_weights, map_location=device))
        print(f"[Train] Resumed weights from: {resume_weights}")

    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    print(f"[Train] Training UltrasoundFanUNet for {epochs} epochs on {len(dataset)} samples...")

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        avg_loss = epoch_loss / len(dataset)
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Loss: {avg_loss:.4f}")

    pth_path = os.path.join(output_dir, "ultrasound_fan_segmenter.pth")
    torch.save(model.state_dict(), pth_path)
    print(f"[Train] Saved PyTorch weights to: {pth_path}")

    onnx_path = os.path.join(output_dir, "ultrasound_fan_segmenter.onnx")
    model.eval()
    export_model = SigmoidExportWrapper(model.cpu()).eval()
    dummy_input = torch.randn(1, 3, img_size[1], img_size[0], device="cpu")

    torch.onnx.export(
        export_model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"[Train] Successfully exported ONNX model to: {onnx_path}")
    return pth_path, onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or fine-tune ultrasound fan segmenter and export ONNX.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="models", help="Output directory")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional dir with images/ and masks/ for fine-tuning")
    parser.add_argument("--resume", type=str, default=None, help="Optional .pth checkpoint to fine-tune from")
    args = parser.parse_args()

    train_and_export(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_dir=args.data_dir,
        resume_weights=args.resume,
    )
