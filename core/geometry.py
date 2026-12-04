"""
Geometric Ultrasound Fan and ROI Calculations.
Implements 3-Point landmark sector calibration (Apex, Left Arc, Right Arc)
matching the SlicerUltrasound standard, plus rectangular ROI masking for linear probes.
"""

import math
from typing import List, Tuple
import cv2
import numpy as np


def compute_sector_mask_3pt(
    shape: Tuple[int, int],
    apex: Tuple[int, int],
    pt_left: Tuple[int, int],
    pt_right: Tuple[int, int],
    inner_deadzone_ratio: float = 0.10,
) -> np.ndarray:
    """
    Computes a binary sector mask from 3 anatomical landmark points:
    1. apex: (x0, y0) - Center of the ultrasound transducer curvature.
    2. pt_left: (x1, y1) - Point on the outer arc at the left boundary.
    3. pt_right: (x2, y2) - Point on the outer arc at the right boundary.

    Returns:
        uint8 binary mask of shape (H, W) where 255 = inside fan, 0 = outside.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    x0, y0 = float(apex[0]), float(apex[1])
    x1, y1 = float(pt_left[0]), float(pt_left[1])
    x2, y2 = float(pt_right[0]), float(pt_right[1])

    # Outer radii
    r1 = math.hypot(x1 - x0, y1 - y0)
    r2 = math.hypot(x2 - x0, y2 - y0)
    r_outer = max(10.0, (r1 + r2) / 2.0)
    r_inner = r_outer * max(0.0, min(0.5, inner_deadzone_ratio))

    # Angles in radians
    a1 = math.atan2(y1 - y0, x1 - x0)
    a2 = math.atan2(y2 - y0, x2 - x0)

    # Ensure angle order is clockwise/counter-clockwise consistent
    # In image coordinates (Y down), sector points downwards
    if a1 > a2:
        # Check angle difference
        diff = a1 - a2
        if diff > math.pi:
            # Arc passes through -pi/pi boundary
            a2 += 2 * math.pi
        else:
            a1, a2 = a2, a1
    else:
        diff = a2 - a1
        if diff > math.pi:
            a1 += 2 * math.pi
            a1, a2 = a2, a1

    num_samples = 64
    angles = np.linspace(a1, a2, num_samples)

    # Outer arc points
    outer_pts = [
        [int(round(x0 + r_outer * math.cos(a))), int(round(y0 + r_outer * math.sin(a)))]
        for a in angles
    ]

    # Inner arc points (in reverse)
    if r_inner > 2.0:
        inner_pts = [
            [int(round(x0 + r_inner * math.cos(a))), int(round(y0 + r_inner * math.sin(a)))]
            for a in reversed(angles)
        ]
        polygon = np.array(outer_pts + inner_pts, dtype=np.int32)
    else:
        polygon = np.array(outer_pts + [[int(round(x0)), int(round(y0))]], dtype=np.int32)

    cv2.fillPoly(mask, [polygon], 255)
    return mask


def compute_rectangular_mask(
    shape: Tuple[int, int],
    pt_tl: Tuple[int, int],
    pt_br: Tuple[int, int],
) -> np.ndarray:
    """
    Computes a rectangular mask for linear array ultrasound transducers.
    pt_tl: (x_min, y_min)
    pt_br: (x_max, y_max)
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1 = max(0, min(pt_tl[0], pt_br[0])), max(0, min(pt_tl[1], pt_br[1]))
    x2, y2 = min(w, max(pt_tl[0], pt_br[0])), min(h, max(pt_tl[1], pt_br[1]))
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask
