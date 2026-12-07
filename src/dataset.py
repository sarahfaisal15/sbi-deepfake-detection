"""Training, validation and test datasets for SBI.

How one training item is made (follows the official SBI code, mapooon/SelfBlendedImages,
src/utils/sbi.py, with the differences listed at the bottom):

  1. Load a saved face crop (PNG, RGB) and its 81 landmarks (.npy) from the AI-Project output.
  2. Training only: flip left-right with probability 0.5.
  3. Make a (real, fake) pair with sbi.self_blend().
  4. Training only: the SAME random colour change and JPEG compression on real and fake,
     so the only difference between them stays the blend.
  5. Crop both around the landmarks (random margin in training, fixed margin otherwise).
  6. Resize to the model's input size (380x380 for EfficientNet-B4) and normalise with
     the backbone's mean / std.

Each item is the pair (real, fake). The training loop puts the reals (label 0) and the
fakes (label 1) together, so a batch of 16 items gives 16 real + 16 fake = 32 images,
the same as the official batch size of 32.

Validation uses the same pipeline without flips or colour changes, and every item has a
fixed random seed, so the validation fakes are identical every epoch.

Differences from the official code (mention these in the report):
  - The official code blends on a large crop of the full frame and does the final crop
    with a RetinaFace box. We blend on our saved crop (50% margin, from AI-Project) and do
    the final crop with the box around the 81 landmarks.
  - Our self_blend (sbi.py, version 2 since 29 Nov) follows the official steps with OpenCV /
    NumPy instead of albumentations. Version 1 (the first SBI-Train runs) was simpler.
  - The official HueSaturationValue step uses limits of +-0.3 on a 0-255 scale, which does
    almost nothing, so we leave it out.
"""
import glob
import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# OpenCV's own thread pool does not mix well with the DataLoader's worker processes
# (it can make workers hang or crash). The workers already run in parallel, so turn it off.
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

try:  # works both as "from src.dataset import ..." and as a plain "import dataset"
    from .sbi import self_blend
except ImportError:
    from sbi import self_blend


# ----------------------------------------------------------------------------------------
# Finding the files
# ----------------------------------------------------------------------------------------
def load_split_ids(split_json):
    """Return the video ids in an official FF++ split file.

    The file is a list of [a, b] pairs; the real videos are a.mp4 and b.mp4.
    """
    with open(split_json) as f:
        pairs = json.load(f)
    return sorted({v for pair in pairs for v in pair})


def find_input(pattern):
    """Find a file or folder among the Kaggle inputs, e.g. find_input("faces/original")."""
    hits = sorted(glob.glob(f"/kaggle/input/notebooks/*/*/{pattern}")
                  or glob.glob(f"/kaggle/input/*/{pattern}")
                  or glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find '{pattern}' in /kaggle/input. "
                                "Check that the AI-Project and Test-Faces notebooks are added as inputs.")
    return hits[0]


def list_face_files(face_root, video_ids, n_frames=8):
    """List the face PNGs of the given videos.

    n_frames: how many faces to take from each video, evenly spaced (the official code
    uses 8). None or 0 means all of them (we saved up to 32 per video).
    Returns (files, missing_video_ids).
    """
    files, missing = [], []
    for v in video_ids:
        pngs = sorted(glob.glob(os.path.join(face_root, v, "*.png")))
        if not pngs:
            missing.append(v)
            continue
        if n_frames and n_frames < len(pngs):
            pngs = [pngs[round(i)] for i in np.linspace(0, len(pngs) - 1, n_frames)]
        files += pngs
    return files, missing


# ----------------------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------------------
def load_face(png_path):
    """Load a saved face crop (as RGB) and its (81, 2) landmarks."""
    img = cv2.imread(png_path)
    if img is None:
        raise IOError(f"Could not read {png_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pts = np.load(png_path[:-4] + ".npy").astype(np.float32)
    return img, pts


def hflip(img, pts):
    """Flip a face left-right. Only the convex hull and the box of the points are used
    later, so the order of the points does not need to be fixed."""
    W = img.shape[1]
    pts = pts.copy()
    pts[:, 0] = W - 1 - pts[:, 0]
    return img[:, ::-1].copy(), pts


def crop_box(pts, H, W, train):
    """Box around the landmarks with some margin, like crop_face() in the official code.

    The base margin is a quarter of the face width / height on each side. In training each
    side gets a random 20-80% of it; otherwise exactly 50%.
    Returns (y0, y1, x0, x1).
    """
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    if train:
        m = [np.random.rand() * 0.6 + 0.2 for _ in range(4)]
    else:
        m = [0.5] * 4
    x0 = max(0, int(x0 - w / 4 * m[0]))
    x1 = min(W, int(x1 + w / 4 * m[1]) + 1)
    y0 = max(0, int(y0 - h / 4 * m[2]))
    y1 = min(H, int(y1 + h / 4 * m[3]) + 1)
    return y0, y1, x0, x1


def to_tensor(img, size, mean, std):
    """uint8 RGB image -> normalised float tensor (3, size, size)."""
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    img = (img - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(img.transpose(2, 0, 1).copy())


def same_augment(real, fake):
    """Apply the SAME random colour change and JPEG compression to real and fake.

    Matches get_transforms() in the official code: RGB shift (p=0.3),
    brightness / contrast (p=0.3), JPEG quality 40-100 (p=0.5).
    """
    pair = [real.astype(np.float32), fake.astype(np.float32)]
    if random.random() < 0.3:  # RGB shift, up to 20 per channel
        shift = np.random.uniform(-20, 20, 3).astype(np.float32)
        pair = [x + shift for x in pair]
    if random.random() < 0.3:  # brightness and contrast, up to 30%
        alpha = 1 + random.uniform(-0.3, 0.3)
        beta = random.uniform(-0.3, 0.3) * 255
        pair = [x * alpha + beta for x in pair]
    pair = [np.clip(x, 0, 255).astype(np.uint8) for x in pair]
    if random.random() < 0.5:  # JPEG compression
        q = random.randint(40, 100)
        out = []
        for x in pair:
            ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
            out.append(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED))
        pair = out
    return pair[0], pair[1]


# ----------------------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------------------
class SBIDataset(Dataset):
    """Real faces in, (real, fake) pairs out.

    files: list of face PNG paths (from list_face_files)
    size, mean, std: from models.data_config(name)
    train: True = random flips, colour changes, JPEG and random crop margins.
           False = fixed seed per item, no extra changes (validation).
    """

    def __init__(self, files, size=380, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                 train=True, seed=0):
        self.files = list(files)
        self.size, self.mean, self.std = size, mean, std
        self.train, self.seed = train, seed

    def __len__(self):
        return len(self.files)

    def make_pair(self, idx):
        img, pts = load_face(self.files[idx])
        if self.train and random.random() < 0.5:
            img, pts = hflip(img, pts)
        real, fake, _ = self_blend(img, pts)
        if self.train:
            real, fake = same_augment(real, fake)
        y0, y1, x0, x1 = crop_box(pts, *img.shape[:2], train=self.train)
        return real[y0:y1, x0:x1], fake[y0:y1, x0:x1]

    def __getitem__(self, idx):
        for attempt in range(10):
            if not self.train:  # the same fake every epoch
                random.seed(self.seed * 1_000_003 + idx)
                np.random.seed((self.seed * 1_000_003 + idx) % (2 ** 32))
            try:
                real, fake = self.make_pair(idx)
                return (to_tensor(real, self.size, self.mean, self.std),
                        to_tensor(fake, self.size, self.mean, self.std))
            except Exception as e:  # a broken file: report it and use another face
                print(f"[SBIDataset] skipped {self.files[idx]}: {e}")
                idx = random.randrange(len(self.files))
        raise RuntimeError("Too many unreadable faces in a row.")


class FaceDataset(Dataset):
    """Test faces without blending, cropped exactly like validation. Returns (tensor, index).

    Use it for evaluation: files are face PNGs from AI-Project (FF++ real test videos)
    or Test-Faces (FF++ fakes and Celeb-DF).
    """

    def __init__(self, files, size=380, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
        self.files = list(files)
        self.size, self.mean, self.std = size, mean, std

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img, pts = load_face(self.files[idx])
        y0, y1, x0, x1 = crop_box(pts, *img.shape[:2], train=False)
        return to_tensor(img[y0:y1, x0:x1], self.size, self.mean, self.std), idx


def pair_batch(batch, device):
    """Turn a batch of (real, fake) pairs into images x and labels y (0 = real, 1 = fake).

    The images are INTERLEAVED (real, fake, real, fake, ...), not "all reals then all fakes".
    With 2 GPUs, DataParallel gives the first half of the batch to GPU 0 and the second half
    to GPU 1. If the halves were "all real" and "all fake", each GPU's batch-norm layers would
    see only one class, and the model could tell real from fake just from the batch
    statistics (a shortcut that does not work at test time). Interleaving gives every GPU
    an equal mix of real and fake.
    """
    real, fake = batch
    x = torch.stack([real, fake], 1).flatten(0, 1).to(device, non_blocking=True)
    y = torch.tensor([0, 1] * len(real)).long().to(device, non_blocking=True)
    return x, y
