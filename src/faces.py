"""Face extraction: find the face in video frames, crop it and save its landmarks.

This is the exact pipeline used in the Kaggle notebooks `AI-Project` (training faces)
and `Test-Faces` (test faces).

For each video we:
  1. take N_FRAMES (32) evenly spaced frames,
  2. find the biggest face with the dlib HOG face detector,
  3. find 81 landmark points on it (dlib 81-point model, file `lm81.dat`),
  4. cut out the face with a 50% margin around the landmarks,
  5. save the crop as `<frame>.png` and the landmarks as `<frame>.npy`.

Saved format:
  - PNG: the face crop. OpenCV saves it as BGR, so read it back with
    `cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)`.
  - NPY: float32 array of shape (81, 2), the (x, y) of each landmark in crop pixels.
    Points 0-67 are the standard dlib 68 points; 68-80 are forehead points.

`lm81.dat` is NOT in this repo (it is a 19.7 MB model file). On Kaggle it is in the
AI-Project notebook output. It was downloaded from:
https://raw.githubusercontent.com/codeniko/shape_predictor_81_face_landmarks/master/shape_predictor_81_face_landmarks.dat
"""
import glob
import os

import cv2
import dlib
import numpy as np

N_FRAMES = 32  # frames sampled per video (the SBI paper also uses 32)


def find_landmark_file():
    """Find lm81.dat among the Kaggle notebook inputs."""
    hits = (glob.glob("/kaggle/input/notebooks/*/*/lm81.dat")
            or glob.glob("/kaggle/input/**/lm81.dat", recursive=True))
    if not hits:
        raise FileNotFoundError("lm81.dat not found. Add the AI-Project notebook as an input.")
    return hits[0]


# The detector and predictor are loaded once, the first time they are needed.
_detector = None
_predictor = None


def _load_models(landmark_path=None):
    global _detector, _predictor
    if _detector is None:
        _detector = dlib.get_frontal_face_detector()
        _predictor = dlib.shape_predictor(landmark_path or find_landmark_file())


def find_points(rgb, detect_max_side=None):
    """Return the 81 landmarks (81, 2) of the biggest face in an RGB image, or None.

    detect_max_side: if set (e.g. 960) and the frame is bigger, the face BOX is found on a
    smaller copy (much faster for 1080p videos such as DFDC). The landmarks are still found
    on the full-size frame, so the saved crop is the same quality. None = the original
    pipeline used for AI-Project and Test-Faces.
    """
    _load_models()
    scale = 1.0
    small = rgb
    if detect_max_side and max(rgb.shape[:2]) > detect_max_side:
        scale = detect_max_side / max(rgb.shape[:2])
        small = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)),
                           interpolation=cv2.INTER_AREA)
    faces = _detector(small, 1)  # 1 = upsample once, helps find small faces
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda f: f.width() * f.height())  # keep the biggest face
    if scale != 1.0:
        face = dlib.rectangle(int(face.left() / scale), int(face.top() / scale),
                              int(face.right() / scale), int(face.bottom() / scale))
    shape = _predictor(rgb, face)
    return np.array([(p.x, p.y) for p in shape.parts()], dtype=np.float32)


def cut_face(rgb, pts, margin=0.5):
    """Crop the face with `margin` extra space on each side.

    Returns (crop, pts_in_crop): the landmarks are shifted into crop coordinates.
    """
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - w * margin))
    y0 = int(max(0, y0 - h * margin))
    x1 = int(min(rgb.shape[1], x1 + w * margin))
    y1 = int(min(rgb.shape[0], y1 + h * margin))
    return rgb[y0:y1, x0:x1], pts - [x0, y0]


def process_video(video_path, out_dir, n_frames=N_FRAMES, detect_max_side=None):
    """Extract faces from one video into out_dir. Returns how many faces were saved."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    for i in np.linspace(0, max(total - 1, 0), n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pts = find_points(rgb, detect_max_side)
        if pts is None:
            continue  # no face in this frame, skip it
        face_img, face_pts = cut_face(rgb, pts)
        cv2.imwrite(f"{out_dir}/{i:04d}.png", cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
        np.save(f"{out_dir}/{i:04d}.npy", face_pts)
        saved += 1
    cap.release()
    return saved


def load_face(png_path):
    """Load a saved face crop (as RGB) and its landmarks from the matching .npy file."""
    img = cv2.cvtColor(cv2.imread(png_path), cv2.COLOR_BGR2RGB)
    pts = np.load(png_path[:-4] + ".npy")
    return img, pts


# To run over many videos in parallel (as on Kaggle):
#   import multiprocessing
#   with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
#       for n in pool.imap_unordered(worker, jobs): ...
# where worker(job) calls process_video(video_path, out_dir).
