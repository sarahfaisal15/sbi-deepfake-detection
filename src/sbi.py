"""Self-Blended Images (SBI): make a "fake" face from a real one.

Idea (Shiohara & Yamasaki, CVPR 2022): take a real face, change a copy of it a little
(colour, brightness, blur or sharpen, small zoom and shift), then blend the copy back
onto the original inside a soft face-shaped mask. The result has a faint blending seam,
like a real deepfake. The model learns to find that seam.

Version 2 (29 Nov) follows the official code (GitHub: mapooon/SelfBlendedImages,
src/utils/sbi.py, src/utils/blend.py, src/utils/funcs.py) step by step, written with
OpenCV / NumPy only (no albumentations, whose API changes between versions):

  1. Mask: 25% of the time drop the 13 forehead points. Then one of 4 face-hull shapes,
     chosen at random (the Face X-ray "random_get_hull" the official README asks to install):
     dfl_full, extended, components, facehull.
  2. Change the source OR the target (50/50), never both:
       RGB shift +-20 (p 0.3), brightness +-10% and contrast +-10% (always), then either
       downscale by 2 or 4 and back up (blur) or sharpen (alpha 0.2-0.5).
  3. Move the source AND the mask together: scale 0.95-1.053, shift x +-3%, y +-1.5%.
     Then bend only the mask with a random elastic deformation (alpha 50, sigma 7).
  4. Soften the mask edge (get_blend_mask): at a random 192-256 px size, blur (kernel 5-25),
     keep only the fully-inside part, blur again (kernel 5-25, sigma 5-45).
  5. Blend ratio from [0.25, 0.5, 0.75, 1, 1, 1].

Left out (on purpose): the HueSaturationValue step, which uses limits of +-0.3 on a
0-255 scale and so changes almost nothing.

Version 1 (20-28 Nov, the first SBI-Train runs) was a simpler version: one mask shape, no
elastic deformation, a different edge blur, and a weaker blur / stronger sharpen.

Usage:
    from src.dataset import load_face
    img, pts = load_face(".../0000.png")
    real, fake, mask = self_blend(img, pts)   # label real = 0, fake = 1
"""
import random

import cv2
import numpy as np

SBI_VERSION = 2


# ----------------------------------------------------------------------------------------
# 1. Mask shapes (Face X-ray / faceswap "DeepFakeMask": dfl_full, components, extended, facehull)
# ----------------------------------------------------------------------------------------
def _fill(mask, groups):
    for g in groups:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate(g).astype(np.int32)), 1.0)
    return mask


def _parts(lm):
    """The 8 convex parts used by 'components' and 'extended' (68-point indices)."""
    return [
        (lm[0:9], lm[17:18]),                               # right jaw
        (lm[8:17], lm[26:27]),                              # left jaw
        (lm[17:20], lm[8:9]),                               # right cheek
        (lm[24:27], lm[8:9]),                               # left cheek
        (lm[19:25], lm[8:9]),                               # nose ridge
        (lm[17:22], lm[27:28], lm[31:36], lm[8:9]),         # right eye
        (lm[22:27], lm[27:28], lm[31:36], lm[8:9]),         # left eye
        (lm[27:31], lm[31:36]),                             # nose
    ]


def face_hull(pts, H, W, kind=None):
    """Binary (H, W) float mask of one of the 4 hull shapes (kind 0-3, random if None)."""
    lm = pts.astype(np.int32)
    kind = random.randrange(4) if kind is None else kind
    mask = np.zeros((H, W), np.float32)
    if kind == 0:    # dfl_full: jaw + mouth, nose ridge, eyes + brows
        return _fill(mask, [
            (lm[0:17], lm[48:68], lm[0:1], lm[8:9], lm[16:17]),
            (lm[27:31], lm[33:34]),
            (lm[17:27], lm[0:1], lm[27:28], lm[16:17], lm[33:34]),
        ])
    if kind == 1:    # extended: components with the eyebrows pushed up the forehead
        lm = lm.copy()
        ml, mr = (lm[36] + lm[0]) // 2, (lm[16] + lm[45]) // 2
        ql, qr = (lm[36] + ml) // 2, (lm[45] + mr) // 2
        bot_l = np.array((ql, lm[36], lm[37], lm[38], lm[39]))
        bot_r = np.array((lm[42], lm[43], lm[44], lm[45], qr))
        top_l, top_r = lm[17:22].copy(), lm[22:27].copy()
        lm[17:22] = top_l + (top_l - bot_l) // 2
        lm[22:27] = top_r + (top_r - bot_r) // 2
        return _fill(mask, _parts(lm))
    if kind == 2:    # components
        return _fill(mask, _parts(lm))
    # facehull: convex hull of all points (81, or 68 if the forehead was dropped)
    cv2.fillConvexPoly(mask, cv2.convexHull(lm), 1.0, lineType=cv2.LINE_AA)
    return mask


# ----------------------------------------------------------------------------------------
# 2. Source / target change (get_source_transforms)
# ----------------------------------------------------------------------------------------
def _sharpen(x, alpha, lightness):
    """albumentations.Sharpen: mix of the identity and a sharpening kernel."""
    keep = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)
    effect = np.array([[-1, -1, -1], [-1, 8 + lightness, -1], [-1, -1, -1]], np.float32)
    k = (1 - alpha) * keep + alpha * effect
    return cv2.filter2D(x, -1, k)


def _change(img):
    """uint8 RGB in, uint8 RGB out. Same steps and ranges as the official source transform."""
    H, W = img.shape[:2]
    x = img.astype(np.float32)
    if random.random() < 0.3:                                   # RGBShift(+-20), p 0.3
        x = x + np.random.uniform(-20, 20, 3).astype(np.float32)
        x = np.clip(x, 0, 255)
    a = 1 + random.uniform(-0.1, 0.1)                           # RandomBrightnessContrast(0.1, 0.1)
    b = random.uniform(-0.1, 0.1) * 255
    x = np.clip(x * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.5:                                   # RandomDownScale: /2 or /4
        r = random.choice([2, 4])
        small = cv2.resize(x, (max(1, int(W / r)), max(1, int(H / r))), interpolation=cv2.INTER_NEAREST)
        x = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    else:                                                       # Sharpen(alpha 0.2-0.5, lightness 0.5-1)
        x = _sharpen(x, random.uniform(0.2, 0.5), random.uniform(0.5, 1.0))
    return x


# ----------------------------------------------------------------------------------------
# 3. Move source + mask together, then bend the mask (randaffine)
# ----------------------------------------------------------------------------------------
def _rand_affine(source, mask):
    H, W = mask.shape
    s = random.uniform(0.95, 1 / 0.95)
    tx = random.uniform(-0.03, 0.03) * W
    ty = random.uniform(-0.015, 0.015) * H
    M = np.float32([[s, 0, (1 - s) * W / 2 + tx],
                    [0, s, (1 - s) * H / 2 + ty]])
    source = cv2.warpAffine(source, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return source, _elastic(mask, alpha=50, sigma=7)


def _elastic(mask, alpha=50, sigma=7):
    """albumentations.ElasticTransform(alpha=50, sigma=7, alpha_affine=0) on the mask."""
    H, W = mask.shape
    dx = cv2.GaussianBlur(np.random.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(np.random.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), sigma) * alpha
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(mask, gx + dx, gy + dy, interpolation=cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_REFLECT_101)


# ----------------------------------------------------------------------------------------
# 4-5. Soft edge and blend ratio (blend.py: get_blend_mask, dynamic_blend)
# ----------------------------------------------------------------------------------------
def _blend_mask(mask):
    H, W = mask.shape
    m = cv2.resize(mask, (random.randint(192, 256), random.randint(192, 256)))
    k1 = random.randrange(5, 26, 2)
    m = cv2.GaussianBlur(m, (k1, k1), 0)
    m = m / max(m.max(), 1e-6)
    m[m < 1] = 0                                     # keep only the part fully inside
    k2 = random.randrange(5, 26, 2)
    m = cv2.GaussianBlur(m, (k2, k2), random.randint(5, 45))
    m = m / max(m.max(), 1e-6)
    return cv2.resize(m, (W, H))


def self_blend(img, pts):
    """Make an SBI training pair from one real face.

    img: RGB uint8 face crop, shape (H, W, 3)
    pts: landmarks in crop coordinates, shape (81, 2)

    Returns (real, fake, mask):
      real: the (possibly changed) target image, label 0
      fake: the blended image, label 1
      mask: the float mask used for blending, shape (H, W)
    Outside the mask, real and fake are identical.
    """
    H, W = img.shape[:2]
    if random.random() < 0.25:            # sometimes drop the 13 forehead points
        pts = pts[:68]
    mask = face_hull(pts, H, W)

    target, source = img.copy(), img.copy()
    if random.random() < 0.5:             # change the source OR the target
        source = _change(source)
    else:
        target = _change(target)

    source, mask = _rand_affine(source, mask)
    if mask.max() == 0:                   # the hull fell outside the crop: plain hull instead
        mask = face_hull(pts, H, W, kind=3)
    mask = _blend_mask(mask) * random.choice([0.25, 0.5, 0.75, 1, 1, 1])

    m = mask[..., None]
    fake = m * source.astype(np.float32) + (1 - m) * target.astype(np.float32)
    return target, np.clip(fake, 0, 255).astype(np.uint8), mask
