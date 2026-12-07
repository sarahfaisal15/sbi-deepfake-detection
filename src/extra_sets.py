"""Extra test sets: build the video list, extract faces, write extra_manifest.csv.

Used by the Extra-Faces notebook (06_extra_faces.ipynb, CPU only, no GPU needed).
The evaluation notebook (SBI-Eval) finds `extra/extra_manifest.csv` in its inputs and
tests on every set listed there, next to FF++ and Celeb-DF.

Every list builder returns a DataFrame with these columns:
  video_path  the .mp4 file
  dataset     e.g. "DFDC", "FakeAVCeleb", "KoDF", "DF-Platter", "FF++", "WhatsApp"
  name        a short unique name for the video inside its dataset
  label       1 = fake, 0 = real
  method      fake method or real-video type (optional)
  quality     e.g. "c23", "c40", "whatsapp" (optional)
  ethnicity, gender, skin_tone, age            (optional, for the fairness tables)

Plug-in sets:
  dfdc_sample()      DFDC Kaggle competition sample (train_sample_videos, 400 labelled videos)
  fakeavceleb()      FakeAVCeleb (has race + gender labels), via fairness.fakeavceleb_list
  ffpp_folder()      FF++ downloaded with download.py at another quality, e.g. c40
  real_fake_folder() a folder with real/ and fake/ subfolders (e.g. WhatsApp-forwarded videos)
  from_csv()         anything else (KoDF, DF-Platter with Fitzpatrick skin tone, ...):
                     a CSV with video_path (or path relative to root) and label, plus any
                     of the optional columns above
"""
import glob
import json
import os

import pandas as pd

COLUMNS = ["video_path", "dataset", "name", "label", "method", "quality",
           "ethnicity", "gender", "skin_tone", "age"]
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def _finish(df):
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["label"] = df["label"].astype(int)
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]].reset_index(drop=True)


def _find_file(name):
    hits = (glob.glob(f"/kaggle/input/*/{name}") or glob.glob(f"/kaggle/input/*/*/{name}")
            or glob.glob(f"/kaggle/input/*/*/*/{name}")
            or glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return sorted(hits)


# ---------------------------------------------------------------------------------------
def dfdc_sample(folder=None):
    """DFDC competition sample: train_sample_videos/ with metadata.json (400 videos).

    Add it in Kaggle with Add Input -> Competitions -> "Deepfake Detection Challenge"
    (you must accept the competition rules once). DFDC has no ethnicity labels.
    About 77 real and 323 fake videos.
    """
    if folder is None:
        hits = _find_file("train_sample_videos/metadata.json")
        if not hits:
            raise FileNotFoundError("DFDC train_sample_videos/metadata.json not found. Add Input -> "
                                    "Competitions -> Deepfake Detection Challenge.")
        folder = os.path.dirname(hits[0])
    with open(os.path.join(folder, "metadata.json")) as f:
        meta = json.load(f)
    rows = [dict(video_path=os.path.join(folder, n), dataset="DFDC", name=os.path.splitext(n)[0],
                 label=int(m["label"] == "FAKE"), method="DFDC fake" if m["label"] == "FAKE" else "real")
            for n, m in meta.items() if os.path.exists(os.path.join(folder, n))]
    return _finish(pd.DataFrame(rows))


def fakeavceleb(root=None, n_real=None, n_fake=100, seed=0):
    """FakeAVCeleb with race and gender labels (balanced sample: n_fake fakes per race).

    root: the folder with meta_data.csv. Only the FACE matters to our detector, so a video
    with a real face and a fake voice (RealVideo-FakeAudio) counts as REAL.
    """
    import fairness
    if root is None:
        hits = _find_file("meta_data.csv")
        if not hits:
            raise FileNotFoundError("FakeAVCeleb meta_data.csv not found: add the FakeAVCeleb dataset.")
        root = os.path.dirname(hits[0])
    df = fairness.balanced_sample(fairness.fakeavceleb_list(root), "group", n_real, n_fake, seed)
    out = pd.DataFrame(dict(
        video_path=df.video_path, dataset="FakeAVCeleb", label=df.label,
        method=[m if l else "real" for m, l in zip(df.method, df.label)],
        ethnicity=df.group, gender=df.gender))
    out["name"] = [os.path.splitext(os.path.relpath(p, root))[0].replace(os.sep, "__")
                   for p in out.video_path]
    return _finish(out[out.video_path.map(os.path.exists)])


def ffpp_folder(root, quality="c40", split_json=None,
                methods=("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")):
    """FF++ at another compression (e.g. c40 from download.py), test split only.

    root: the folder that has original/ and the method folders, each with *.mp4
    (download.py's layout original_sequences/youtube/c40/videos is also found).
    """
    if split_json is None:
        split_json = _find_file("splits/test.json")[0]
    with open(split_json) as f:
        pairs = json.load(f)

    def folder(kind):
        for p in [os.path.join(root, kind),
                  os.path.join(root, "original_sequences", "youtube", quality, "videos") if kind == "original" else
                  os.path.join(root, "manipulated_sequences", kind, quality, "videos")]:
            if os.path.isdir(p):
                return p
        return None

    rows = []
    real_dir = folder("original")
    for v in sorted({v for p in pairs for v in p}):
        if real_dir and os.path.exists(os.path.join(real_dir, f"{v}.mp4")):
            rows.append(dict(video_path=os.path.join(real_dir, f"{v}.mp4"), name=f"original_{v}",
                             label=0, method="real"))
    for m in methods:
        d = folder(m)
        if not d:
            print(f"ffpp_folder: no folder for {m}, skipped")
            continue
        for a, b in pairs:
            for v in (f"{a}_{b}", f"{b}_{a}"):
                p = os.path.join(d, f"{v}.mp4")
                if os.path.exists(p):
                    rows.append(dict(video_path=p, name=f"{m}_{v}", label=1, method=m))
    df = pd.DataFrame(rows)
    df["dataset"], df["quality"] = f"FF++", quality
    return _finish(df)


def real_fake_folder(root, dataset, quality=None, real_dir="real", fake_dir="fake"):
    """Videos in root/real/ (label 0) and root/fake/ (label 1), e.g. our WhatsApp set.
    A subfolder inside real/ or fake/ becomes the `method` (e.g. fake/Deepfakes/x.mp4)."""
    rows = []
    for sub, label in [(real_dir, 0), (fake_dir, 1)]:
        base = os.path.join(root, sub)
        for p in sorted(glob.glob(os.path.join(base, "**", "*"), recursive=True)):
            if p.lower().endswith(VIDEO_EXT):
                rel = os.path.relpath(p, base)
                method = rel.split(os.sep)[0] if os.sep in rel else ("real" if label == 0 else "fake")
                rows.append(dict(video_path=p, name=f"{sub}__" + os.path.splitext(rel)[0].replace(os.sep, "__"),
                                 label=label, method=method))
    df = pd.DataFrame(rows)
    df["dataset"], df["quality"] = dataset, quality
    return _finish(df)


def from_csv(csv_path, dataset, root=""):
    """Any labelled set (KoDF, DF-Platter, ...). The CSV needs `video_path` (absolute, or
    relative to root) and `label` (1 = fake). Optional: method, quality, ethnicity, gender,
    skin_tone (e.g. Fitzpatrick I-VI), age, name."""
    df = pd.read_csv(csv_path)
    df["video_path"] = [p if os.path.isabs(p) else os.path.join(root, p) for p in df.video_path]
    if "name" not in df:
        df["name"] = [os.path.splitext(os.path.relpath(p, root or "/"))[0].replace(os.sep, "__")
                      for p in df.video_path]
    df["dataset"] = dataset
    return _finish(df)


# ---------------------------------------------------------------------------------------
def _job(args):
    video_path, out_dir, n_frames, detect_max_side = args
    import faces
    try:
        return out_dir, faces.process_video(video_path, out_dir, n_frames, detect_max_side)
    except Exception as e:  # a broken video: report and go on
        print(f"failed {video_path}: {e}", flush=True)
        return out_dir, 0


def extract_all(videos, out_root="/kaggle/working/extra", n_frames=32, detect_max_side=960,
                workers=None, time_limit_h=11.0):
    """Extract faces for every video (all CPU cores), skip videos already done, and write
    out_root/extra_manifest.csv. Can be run again to continue after a stop."""
    import multiprocessing
    import time
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    os.makedirs(out_root, exist_ok=True)
    videos = videos.copy()
    videos["out"] = [f"{d}/{q + '/' if isinstance(q, str) and q else ''}{n}"
                     for d, q, n in zip(videos.dataset, videos.quality, videos.name)]
    assert videos.out.is_unique, "two videos got the same output folder; make `name` unique"
    log_path = os.path.join(out_root, "extra_manifest.csv")
    done = {}
    if os.path.exists(log_path):
        old = pd.read_csv(log_path)
        done = dict(zip(old.out, old.faces_saved))
    jobs = [(p, os.path.join(out_root, o), n_frames, detect_max_side)
            for p, o in zip(videos.video_path, videos.out) if o not in done]
    print(f"{len(videos)} videos, {len(done)} already done, {len(jobs)} to extract")
    t0, results = time.time(), {}
    with multiprocessing.get_context("fork").Pool(workers or os.cpu_count()) as pool:
        for out_dir, n in tqdm(pool.imap_unordered(_job, jobs), total=len(jobs)):
            results[os.path.relpath(out_dir, out_root)] = n
            if time.time() - t0 > time_limit_h * 3600:
                print("Time limit reached: saving what is done. Run again to continue.")
                pool.terminate()
                break
    done.update(results)
    videos["faces_saved"] = videos.out.map(done)
    videos = videos[videos.faces_saved.notna()]
    videos.drop(columns=["video_path"]).to_csv(log_path, index=False)
    print(videos.groupby(["dataset", "label"]).faces_saved.agg(videos="count", faces="sum"))
    print("Videos with no face found:", int((videos.faces_saved == 0).sum()))
    return videos
