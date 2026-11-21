r"""
Dataset breakdown for FaceForensics++ (your downloaded subset) and Celeb-DF v2.

How to run on your laptop:
    1. Put this file in D:\AI-Project (next to the FFpp and Celeb-DF-v2 folders).
    2. Open a command window in that folder and run:  python dataset_breakdown.py

Output: tables printed in the window, and CSV files saved to
        D:\AI-Project\breakdown so you can copy them into your report.
"""
import os
import re
import glob
import json
import urllib.request

import cv2
import pandas as pd

# ---------------------------------------------------------------- settings
PROJECT = r"D:\AI-Project"
FFPP_DIR = os.path.join(PROJECT, "FFpp")          # created by download.py
CELEB_DIR = os.path.join(PROJECT, "Celeb-DF-v2")  # unzipped Celeb-DF folder
OUT_DIR = os.path.join(PROJECT, "breakdown")
FACE_CHECK_VIDEOS = 50    # videos sampled per dataset for the face check
FACE_CHECK_FRAMES = 5     # frames checked per sampled video
AUDIT_PER_LABEL = 15      # real + fake videos per dataset for manual audit
REVIEWERS = ["Sarah", "Zainab", "Abdul"]
SEED = 0

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.width", 200)


# ---------------------------------------------------------------- helpers
def video_info(path):
    """Basic properties of one video file."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "fps": round(fps, 2),
        "frames": frames,
        "width": width,
        "height": height,
        "duration_s": round(frames / fps, 2) if fps > 0 else 0.0,
        "size_mb": round(os.path.getsize(path) / 1e6, 2),
    }


def show(title, df):
    """Print a table and save it as CSV."""
    print(f"\n=== {title} ===")
    print(df.to_string())
    fname = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".csv"
    df.to_csv(os.path.join(OUT_DIR, fname))


# ---------------------------------------------------------------- scanners
def scan_ffpp(root):
    """FaceForensics++: original_sequences/... (real), manipulated_sequences/<method>/... (fake).
    Real files are named 000.mp4; fakes are named 000_003.mp4 (two video IDs)."""
    rows = []
    for p in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True):
        parts = p.split(os.sep)
        name = os.path.splitext(os.path.basename(p))[0]
        if "original_sequences" in parts:
            category, label, ids = "original", "real", [name]
        else:
            category = parts[parts.index("manipulated_sequences") + 1]
            label, ids = "fake", name.split("_")
        rows.append({
            "dataset": "FaceForensics++",
            "path": os.path.relpath(p, root),
            "abs_path": p,
            "category": category,
            "label": label,
            "compression": next((c for c in ("raw", "c23", "c40") if c in parts), "?"),
            "id_a": ids[0],
            "id_b": ids[1] if len(ids) > 1 else None,
            **video_info(p),
        })
    return pd.DataFrame(rows)


def find_celeb_root(base):
    """The zip may unzip into a nested folder; find the one holding Celeb-real."""
    hits = glob.glob(os.path.join(base, "**", "Celeb-real"), recursive=True)
    return os.path.dirname(hits[0]) if hits else None


def scan_celeb(root):
    """Celeb-DF v2: Celeb-real/id0_0000.mp4, Celeb-synthesis/id0_id1_0000.mp4,
    YouTube-real/00000.mp4, plus List_of_testing_videos.txt for the official test split."""
    test = set()
    lst = os.path.join(root, "List_of_testing_videos.txt")
    if os.path.exists(lst):
        with open(lst) as f:
            for line in f:
                bits = line.split()
                if len(bits) == 2:
                    test.add(bits[1])
    rows = []
    for p in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True):
        rel = os.path.relpath(p, root).replace(os.sep, "/")
        folder = rel.split("/")[0]
        name = os.path.splitext(os.path.basename(p))[0]
        ids = re.findall(r"id(\d+)", name)
        rows.append({
            "dataset": "Celeb-DF v2",
            "path": rel,
            "abs_path": p,
            "category": folder,
            "label": "fake" if "synthesis" in folder.lower() else "real",
            "compression": "as released",
            "id_a": ids[0] if ids else None,
            "id_b": ids[1] if len(ids) > 1 else None,
            "split": "test" if rel in test else "train",
            **video_info(p),
        })
    return pd.DataFrame(rows)


def add_ffpp_splits(df):
    """Attach the official FF++ train/val/test split (fetched from the authors' GitHub)."""
    url = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
    split_of = {}
    for s in ("train", "val", "test"):
        try:
            pairs = json.load(urllib.request.urlopen(url.format(s), timeout=30))
        except Exception as e:
            print(f"Could not fetch FF++ {s} split ({e}); marking as unknown.")
            return df.assign(split="unknown")
        for a, b in pairs:
            for key in (a, b, f"{a}_{b}", f"{b}_{a}"):
                split_of[key] = s
    names = df["path"].map(lambda p: os.path.splitext(os.path.basename(p))[0])
    return df.assign(split=names.map(split_of).fillna("unknown"))


# ---------------------------------------------------------------- tables
def overview(df):
    rows = {}
    for name, d in df.groupby("dataset"):
        ids = set(d["id_a"].dropna()) | set(d["id_b"].dropna())
        rows[name] = {
            "Videos": len(d),
            "Real": int((d["label"] == "real").sum()),
            "Fake": int((d["label"] == "fake").sum()),
            "Real : Fake": f"1 : {((d['label'] == 'fake').sum() / max((d['label'] == 'real').sum(), 1)):.1f}",
            "Total hours": round(d["duration_s"].sum() / 3600, 2),
            "Distinct identities": len(ids),
            "Size (GB)": round(d["size_mb"].sum() / 1000, 2),
        }
    return pd.DataFrame(rows).T


def by_category(df):
    g = df.groupby(["dataset", "category", "label"])
    out = pd.DataFrame({
        "Videos": g.size(),
        "Hours": (g["duration_s"].sum() / 3600).round(2),
        "Mean length (s)": g["duration_s"].mean().round(1),
    })
    out["Share of dataset"] = (
        out["Videos"] / out.groupby(level="dataset")["Videos"].transform("sum") * 100
    ).round(2).astype(str) + "%"
    return out


def properties(df):
    rows = {}
    for name, d in df.groupby("dataset"):
        res = (d["width"].astype(str) + "x" + d["height"].astype(str)).value_counts()
        fps = d["fps"].round().astype(int).value_counts()
        rows[name] = {
            "Most common resolutions": ", ".join(f"{k} ({v})" for k, v in res.head(3).items()),
            "Distinct resolutions": len(res),
            "Frame rates (fps)": ", ".join(f"{k} ({v})" for k, v in fps.head(3).items()),
            "Min length (s)": d["duration_s"].min(),
            "Median length (s)": d["duration_s"].median(),
            "Max length (s)": d["duration_s"].max(),
            "Videos shorter than 10 s": int((d["duration_s"] < 10).sum()),
        }
    return pd.DataFrame(rows).T


def concentration(df):
    """How much of each dataset comes from its most frequent identities."""
    rows = {}
    for name, d in df.groupby("dataset"):
        counts = d["id_a"].dropna().value_counts()
        if counts.empty:
            continue
        rows[name] = {
            "Identities (first ID)": len(counts),
            "Top 5 identities' share": f"{counts.head(5).sum() / len(d) * 100:.2f}%",
            "Max videos per identity": int(counts.max()),
            "Median videos per identity": float(counts.median()),
        }
    return pd.DataFrame(rows).T


def splits(df):
    return pd.crosstab([df["dataset"], df["split"]], df["label"], margins=True)


def face_check(df):
    """Automated quality check: does a face detector find exactly one face?
    Matters for rPPG, because we need a clearly visible face to measure a pulse."""
    if not hasattr(cv2, "CascadeClassifier"):
        print("This OpenCV version has no face detector. Run:  python -m pip install \"opencv-python<5\"")
        return pd.DataFrame({"note": ["face check skipped"]})
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        print("Face detector file not found in this OpenCV install; skipping face check.")
        return pd.DataFrame({"note": ["face check skipped"]})
    rows = []
    for name, d in df.groupby("dataset"):
        sample = d.sample(min(FACE_CHECK_VIDEOS, len(d)), random_state=SEED)
        for _, r in sample.iterrows():
            cap = cv2.VideoCapture(r["abs_path"])
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            counts = []
            for i in range(FACE_CHECK_FRAMES):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / FACE_CHECK_FRAMES))
                ok, frame = cap.read()
                if not ok:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
                counts.append(len(faces))
            cap.release()
            rows.append({"dataset": name, "label": r["label"], "checked": len(counts),
                         "one": sum(c == 1 for c in counts),
                         "none": sum(c == 0 for c in counts),
                         "many": sum(c > 1 for c in counts)})
    res = pd.DataFrame(rows).groupby(["dataset", "label"]).sum()
    out = pd.DataFrame({
        "Frames checked": res["checked"],
        "Exactly one face": (res["one"] / res["checked"] * 100).round(1).astype(str) + "%",
        "No face found": (res["none"] / res["checked"] * 100).round(1).astype(str) + "%",
        "More than one face": (res["many"] / res["checked"] * 100).round(1).astype(str) + "%",
    })
    return out


def audit_sheet(df):
    """Random videos for the group to watch and judge by hand (like a manual audit)."""
    parts = []
    for (name, label), d in df.groupby(["dataset", "label"]):
        parts.append(d.sample(min(AUDIT_PER_LABEL, len(d)), random_state=SEED))
    sheet = pd.concat(parts)[["dataset", "label", "path", "duration_s"]].reset_index(drop=True)
    sheet["reviewer"] = [REVIEWERS[i % len(REVIEWERS)] for i in range(len(sheet))]
    for col in ["face_clearly_visible (Y/N)", "lighting_ok (Y/N)",
                "head_mostly_still (Y/N)", "label_looks_correct (Y/N/unsure)", "notes"]:
        sheet[col] = ""
    sheet.to_csv(os.path.join(OUT_DIR, "manual_audit_sheet.csv"), index=False)
    return sheet


# ---------------------------------------------------------------- main
frames = []
if os.path.isdir(FFPP_DIR):
    print("Scanning FaceForensics++ ...")
    frames.append(add_ffpp_splits(scan_ffpp(FFPP_DIR)))
else:
    print(f"FaceForensics++ folder not found at {FFPP_DIR}; skipping.")

celeb_root = find_celeb_root(CELEB_DIR) if os.path.isdir(CELEB_DIR) else None
if celeb_root:
    print("Scanning Celeb-DF v2 (a few minutes) ...")
    frames.append(scan_celeb(celeb_root))
else:
    print(f"Celeb-DF v2 not found under {CELEB_DIR}; unzip it first. Skipping.")

if not frames:
    raise SystemExit("No datasets found. Check the folder paths at the top of this file.")

df = pd.concat(frames, ignore_index=True)
df.drop(columns=["abs_path"]).to_csv(os.path.join(OUT_DIR, "all_videos.csv"), index=False)

show("1 Dataset overview", overview(df))
show("2 Videos by category", by_category(df))
show("3 Video properties", properties(df))
show("4 Identity concentration", concentration(df))
show("5 Official splits", splits(df))
print("\nRunning face-detection check on sampled frames ...")
show("6 Face detection check", face_check(df))
sheet = audit_sheet(df)
print(f"\nManual audit sheet with {len(sheet)} videos saved to {OUT_DIR}/manual_audit_sheet.csv")
print(f"All tables saved as CSV in {OUT_DIR}")
