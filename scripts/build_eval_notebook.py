"""Build notebooks/05_sbi_evaluate.ipynb from the src/ files (run from the repo root:
    python scripts/build_eval_notebook.py)."""
import sys
import nbformat as nbf

SRC = sys.argv[1] if len(sys.argv) > 1 else "src"
OUT = sys.argv[2] if len(sys.argv) > 2 else "notebooks/05_sbi_evaluate.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# SBI-Eval: test a trained detector and find where it fails

This notebook **does not train anything**. It loads a trained model (`best.pth`), scores every
test video, and makes:

1. **The results table**: video-level AUC on FF++ (each fake method vs the 140 real test videos)
   and on Celeb-DF, next to the SBI paper's numbers (Celeb-DF **93.18%**).
2. **One summary picture** to screenshot for sir (AUC per test set + loss curves).
3. **Failure-analysis tables**: results split by quality (c23 / c40), fake method, and, when the
   labels exist, ethnicity, gender and skin tone.
4. **CSV files** with the score of every video, so other models and the voting ensemble can reuse them.

It works for **any** of our 5 models: just add that model's training notebook as an input.

**Inputs to add (right-hand panel → Add Input → Your Work → Notebooks):**
- **SBI-Train-2** (the model: `sbi_efficientnet/best.pth` and `log.csv`). Do **not** add the old
  **SBI-Train**: it was trained before the 2-GPU bug fix (27 Nov) and is not usable.
- **AI-Project** (FF++ real test faces)
- **Test-Faces** (FF++ fake faces, Celeb-DF faces, `splits/`)
- *(optional, later)* **Extra-Faces** (DFDC, FakeAVCeleb, KoDF, DF-Platter, c40, WhatsApp faces)

**Accelerator:** GPU T4 x2 (scoring ~39,000 faces takes about 10-20 minutes). Internet can be off.
""")

md("## Step 1: settings and setup check\nChange nothing for the first run. Every line should say ✅.")
code(r'''
# ---------------- settings ----------------
MODEL_FOLDER = "sbi_efficientnet"   # the output folder of the training notebook (sbi_xception, ...)
CHECKPOINT   = "best.pth"           # best.pth = best validation AUC
QUICK_TEST   = False                # True = only 5 videos per group (a 1-minute check of the code)
N_FRAMES     = 32                   # faces per video (the paper uses 32)
THRESHOLD    = 0.5                  # P(fake) above this = "fake" (only used for error rates)
ATTRIBUTES_CSV = None               # optional: CSV with video + ethnicity/gender/skin_tone columns
# ------------------------------------------

import os, sys, glob, shutil
import torch
def find(p):   # look in the usual Kaggle input places (no slow search through all files)
    return sorted(glob.glob(f"/kaggle/input/notebooks/*/*/{p}") or glob.glob(f"/kaggle/input/*/{p}")
                  or glob.glob(f"/kaggle/input/*/*/{p}"))
ok = True
def check(good, text, fix=""):
    global ok
    ok = ok and good
    print(("✅ " if good else "❌ ") + text + ("" if good else f"   ->  {fix}"))

n_gpu = torch.cuda.device_count()
check(n_gpu > 0, f"GPU: {n_gpu} x {torch.cuda.get_device_name(0) if n_gpu else 'none'}",
      "Session options -> Accelerator -> GPU T4 x2 (on CPU this takes many hours)")
def _fixed(p):   # trained after the 27 Nov 2-GPU batch-norm fix? (train.py CODE_VERSION >= 2)
    return torch.load(p, map_location="cpu", weights_only=False, mmap=True).get("code_version", 1) >= 2
_all = find(f"{MODEL_FOLDER}/{CHECKPOINT}")
ckpts = [p for p in _all if _fixed(p)]
for p in _all:
    if p not in ckpts:
        print(f"⚠️  Skipping {p}: trained before the 2-GPU bug fix, so its results are not valid.")
check(bool(ckpts), f"Model: {ckpts[0] if ckpts else 'not found'}",
      f"Add Input -> Your Work -> the training notebook (it must have {MODEL_FOLDER}/{CHECKPOINT})")
CKPT = ckpts[0] if ckpts else None
LOG_CSV = os.path.join(os.path.dirname(CKPT), "log.csv") if CKPT else None
check(bool(LOG_CSV) and os.path.exists(LOG_CSV), "Training log.csv found", "the loss-curve panel will be skipped")
check(bool(find("faces/original")), "AI-Project faces", "Add Input -> AI-Project")
check(bool(find("faces/test_log.csv")), "Test-Faces faces", "Add Input -> Test-Faces")
extra = find("extra/extra_manifest.csv") + find("extra_manifest.csv")
print("ℹ️  Extra test sets:", extra if extra else "none yet (that's fine)")
print("\nALL GOOD, go to Step 2" if ok else "\nFix the ❌ lines first (the log.csv line is optional).")
''')

md("## Step 2: write our code files\nJust run these cells. Each prints `Writing ...` or `Overwriting ...`.")
code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)")
for f in ["sbi.py", "dataset.py", "models.py", "evaluate.py"]:
    code(f"%%writefile /kaggle/working/src/{f}\n" + open(f"{SRC}/{f}").read())

md("## Step 3: load the model")
code(r'''
sys.path.insert(0, "/kaggle/working/src")
import importlib, evaluate as E
importlib.reload(E)
import pandas as pd
from IPython.display import display, Image
pd.set_option("display.width", 200, "display.max_columns", 30)

net, info = E.load_detector(CKPT)
TAG = info["model"] + ("_quick" if QUICK_TEST else "")
OUT = f"/kaggle/working/eval_{TAG}"
os.makedirs(OUT, exist_ok=True)
print(f"Loaded {info['model']} ({info['params_m']} M params), epoch {info['epoch']}, "
      f"input {info['size']}x{info['size']}, best during training: {info['best']}")
''')

md("## Step 4: list the test videos")
code(r'''
videos_list = E.test_manifest(max_per_group=5 if QUICK_TEST else None)
if ATTRIBUTES_CSV:
    videos_list = E.attach_attributes(videos_list, ATTRIBUTES_CSV)
videos_list.drop(columns="face_dir").to_csv(f"{OUT}/test_videos.csv", index=False)
display(videos_list.groupby(["dataset", "method", "label"], dropna=False).size().rename("videos").reset_index())
print("Total:", len(videos_list), "videos")
''')

md("""
## Step 5: score every face (the only step that uses the GPU)
Scores are saved as they go. If a scored CSV from an earlier run of this notebook is added as an
input, those videos are **not** scored again (saves GPU time).
""")
code(r'''
CACHE = f"{OUT}/frame_scores.csv"
old = find(f"eval_{TAG}/frame_scores.csv")
if old and not os.path.exists(CACHE):
    shutil.copy(old[0], CACHE)
    print("Re-using scores from", old[0])
frames = E.score_frames(net, info, videos_list, cache_csv=CACHE, n_frames=N_FRAMES,
                        batch_size=64, workers=4)
del net; torch.cuda.empty_cache()     # free the GPU, everything below is CPU only
videos = E.video_scores(frames, videos_list)
videos.to_csv(f"{OUT}/video_scores.csv", index=False)
print("Saved", f"{OUT}/video_scores.csv", "with", len(videos), "videos")
''')

md("""
## Step 6: the results (📸 screenshot this for sir)
AUC is in %. `CI_low`/`CI_high` = 95% interval. `missed_fakes` = % of fake videos called real,
`false_alarms` = % of real videos called fake (both at P(fake) ≥ 0.5).
""")
code(r'''
table = E.results_table(videos, THRESHOLD)
table.to_csv(f"{OUT}/results_table.csv", index=False)
display(table[["test_set", "n_real", "n_fake", "AUC", "CI_low", "CI_high", "paper_AUC", "gap_vs_paper",
               "AP", "acc", "missed_fakes", "false_alarms"]])
png = E.results_figure(table, info, LOG_CSV, f"{OUT}/results_summary.png")
display(Image(png))
c = table.set_index("test_set").AUC.get("Celeb-DF")
if c == c:
    gap = c - 93.18
    print(f"Celeb-DF AUC {c:.2f}% vs paper 93.18% (difference {gap:+.2f} points): "
          + ("close to the paper, the replication works ✅" if gap > -5 else
             "well below the paper, check the setup before building on it ⚠️"))
''')
code(r'''
png = E.roc_figure(videos, out_png=f"{OUT}/roc_curves.png")
if png: display(Image(png))
''')

md("""
## Step 7: where does it fail? (failure analysis)
One table per kind of group. Read it like: *"on c40 it misses 30% of fakes, on c23 only 5%"*.
Tables only appear for columns that have labels (ethnicity etc. appear once Extra-Faces or an
attributes CSV is added).
""")
code(r'''
tables = E.all_breakdowns(videos, THRESHOLD, min_videos=5 if QUICK_TEST else 10)
for col, t in tables.items():
    print(f"\n===== by {col} =====")
    display(t)
    t.to_csv(f"{OUT}/breakdown_by_{col}.csv", index=False)
''')

md("## Step 8: the worst mistakes\nOne face from each video the model got most wrong. Look for patterns (blur, dark, side view, glasses, skin tone...).")
code(r'''
hard = E.hardest_videos(videos, k=8)
hard.to_csv(f"{OUT}/hardest_videos.csv", index=False)
display(hard[["mistake", "dataset", "method", "video", "score", "n_faces"]])
png = E.mistakes_figure(hard, frames, f"{OUT}/hardest_videos.png")
if png: display(Image(png))
''')

md("""
## Step 9 (later): voting ensemble
When more models are evaluated, put their `video_scores.csv` files here (add their SBI-Eval
versions as inputs). This needs no GPU.
""")
code(r'''
ENSEMBLE = {
    # "efficientnet": "/kaggle/input/.../eval_efficientnet/video_scores.csv",
    # "xception":     "/kaggle/input/.../eval_xception/video_scores.csv",
}
if len(ENSEMBLE) >= 2:
    ens = E.ensemble(ENSEMBLE, how="mean")
    ens.to_csv("/kaggle/working/ensemble_video_scores.csv", index=False)
    display(E.results_table(ens, THRESHOLD))
else:
    print("Skipped: add 2 or more models to ENSEMBLE first.")
''')

md("## Step 10: list the saved files")
code(r'''
for f in sorted(os.listdir(OUT)):
    print(f"{f:32s} {os.path.getsize(f'{OUT}/{f}') / 1e6:7.2f} MB")
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
