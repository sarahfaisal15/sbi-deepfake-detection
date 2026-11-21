"""Self-Blended Images (SBI): make a "fake" face from a real one.

Idea (Shiohara & Yamasaki, CVPR 2022): take a real face, change a copy of it a little
(colour, brightness, blur or sharpen, small zoom and shift), then blend the copy back
onto the original inside a soft face-shaped mask. The result has a faint blending seam,
like a real deepfake. The model learns to find that seam.

This is a SIMPLIFIED re-implementation, visually checked in the `SBI-Blending` notebook.
The official code (GitHub: mapooon/SelfBlendedImages) also uses albumentations transforms,
random elastic mask deformation, more landmark-hull variants and a specific crop/resize
to 380x380. Note any differences in the report.

Usage:
    from src.faces import load_face
    img, pts = load_face(".../0000.png")
    real, fake, mask = self_blend(img, pts)   # label real = 0, fake = 1
"""
import random

import cv2
import numpy as np

# 3x3 sharpening filter
_SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)


def _make_mask(pts, H, W):
    """Soft face-shaped mask with values from 0 to 1 and a random blend strength."""
    face = min(H, W)
    if random.random() < 0.25:  # sometimes drop the forehead points (as in the paper)
        pts = pts[:68]
    mask = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts.astype(np.int32)), 1.0)

    # Randomly shrink or grow the mask a little.
    k = max(3, int(face * random.uniform(0.02, 0.08))) | 1  # "| 1" makes it odd
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.erode(mask, kernel) if random.random() < 0.5 else cv2.dilate(mask, kernel)

    # Blur the edge twice so the blend fades in softly.
    for _ in range(2):
        b = max(3, int(face * random.uniform(0.05, 0.2))) | 1
        mask = cv2.GaussianBlur(mask, (b, b), 0)
    mask = mask / max(mask.max(), 1e-6)

    # Blend ratio: how strongly the source shows through (often 1 = full).
    mask *= random.choice([0.25, 0.5, 0.75, 1, 1, 1])
    return mask


def _change(x, H, W):
    """Small random colour / brightness change, then blur or sharpen."""
    x = x * random.uniform(0.9, 1.1) + random.uniform(-15, 15)  # contrast + brightness
    x = x + np.random.uniform(-15, 15, 3)                       # shift each colour channel
    if random.random() < 0.5:
        s = random.uniform(0.5, 0.9)                            # blur by shrinking then growing
        small = cv2.resize(x, (max(1, int(W * s)), max(1, int(H * s))))
        x = cv2.resize(small, (W, H))
    else:
        x = cv2.filter2D(x, -1, _SHARPEN)                       # sharpen
    return x


def self_blend(img, pts):
    """Make an SBI training pair from one real face.

    img: RGB uint8 face crop, shape (H, W, 3)
    pts: landmarks in crop coordinates, shape (81, 2)

    Returns (real, fake, mask):
      real: the (possibly changed) target image, label 0
      fake: the blended image, label 1
      mask: the float mask used for blending, shape (H, W)
    real and fake differ ONLY inside the blended face area.
    """
    H, W = img.shape[:2]
    mask = _make_mask(pts, H, W)

    target = img.astype(np.float32)
    source = target.copy()
    # Change either the source or the target (never both).
    # If the target changes, it is also returned as the real image, so the
    # background of real and fake always matches (bug fixed in SBI-Blending).
    if random.random() < 0.5:
        source = _change(source, H, W)
    else:
        target = _change(target, H, W)

    # Small zoom (95-105%) and shift (up to 3%) of the source.
    sc = random.uniform(0.95, 1.05)
    tx = random.uniform(-0.03, 0.03) * W
    ty = random.uniform(-0.03, 0.03) * H
    M = np.float32([[sc, 0, (1 - sc) * W / 2 + tx],
                    [0, sc, (1 - sc) * H / 2 + ty]])
    source = cv2.warpAffine(source, M, (W, H), borderMode=cv2.BORDER_REFLECT)

    # Blend: inside the mask use the source, outside keep the target.
    m = mask[..., None]
    fake = m * source + (1 - m) * target

    def to8(x):
        return np.clip(x, 0, 255).astype(np.uint8)

    return to8(target), to8(fake), mask
