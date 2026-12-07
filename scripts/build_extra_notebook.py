"""Build notebooks/06_extra_faces.ipynb from the src/ files (run from the repo root:
    python scripts/build_extra_notebook.py)."""
import sys
import nbformat as nbf

SRC = sys.argv[1] if len(sys.argv) > 1 else "src"
OUT = sys.argv[2] if len(sys.argv) > 2 else "notebooks/06_extra_faces.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Extra-Faces: face crops for the new test sets (CPU only, no GPU)

Cuts out the faces of extra test videos with **exactly the same pipeline** as Test-Faces
(32 frames, dlib face + 81 landmarks, 50% margin), so the SBI-Eval notebook can test on them.
It writes `extra/extra_manifest.csv` plus the face folders.

Sets you can switch on in Step 1:
| Set | How to add it in Kaggle | Labels for the fairness tables |
|---|---|---|
| **DFDC sample** (400 videos) | Add Input → Competitions → *Deepfake Detection Challenge* (accept the rules once) | none |
| **FakeAVCeleb** | add the dataset once access is approved | ethnicity, gender |
| **KoDF**, **DF-Platter** | add the dataset + a small CSV (`video_path,label,...`) | skin_tone (Fitzpatrick), etc. |
| **FF++ c40** | a notebook output / dataset made with `download.py -c c40` | quality = c40 |
| **WhatsApp** | a dataset with `real/` and `fake/` folders | quality = whatsapp |

**Also add:** AI-Project (for `lm81.dat`) and Test-Faces (for `splits/`).
**Accelerator: None (CPU).** This saves the shared GPU hours. 400 DFDC videos take roughly 1 to 2 hours.
""")

md("## Step 1: choose the sets\nSet `True` or a path for each set you have added as an input. Leave the rest as they are.")
code(r'''
DFDC_SAMPLE      = True    # DFDC competition sample (train_sample_videos)
FAKEAVCELEB      = False   # True once the FakeAVCeleb dataset is added
FAKEAVCELEB_FAKES_PER_GROUP = 100
FFPP_C40_FOLDER  = None    # e.g. "/kaggle/input/notebooks/sarahfaisal05/ffpp-c40/FFpp_c40"
WHATSAPP_FOLDER  = None    # folder with real/ and fake/ subfolders
KODF_CSV         = None    # (csv_path, root_folder)
DFPLATTER_CSV    = None    # (csv_path, root_folder); CSV may include a skin_tone column
QUICK_TEST       = False   # True = 4 videos per set, to check everything works first

import glob, os, sys
lm = glob.glob("/kaggle/input/notebooks/*/*/lm81.dat") or glob.glob("/kaggle/input/**/lm81.dat", recursive=True)
print(("✅ " if lm else "❌ ") + f"lm81.dat: {lm[0] if lm else 'not found -> Add Input -> AI-Project'}")
sp = glob.glob("/kaggle/input/notebooks/*/*/splits/test.json")
print(("✅ " if sp else "ℹ️  ") + f"splits/test.json: {sp[0] if sp else 'not found (only needed for FF++ c40)'}")
print("CPU cores:", os.cpu_count())
''')

md("## Step 2: write our code files\nJust run these cells.")
code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)")
for f in ["faces.py", "fairness.py", "extra_sets.py"]:
    code(f"%%writefile /kaggle/working/src/{f}\n" + open(f"{SRC}/{f}").read())

md("## Step 3: list the videos")
code(r'''
sys.path.insert(0, "/kaggle/working/src")
import pandas as pd, extra_sets as X
from IPython.display import display
parts = []
def add(name, fn):
    try:
        df = fn()
        parts.append(df)
        print(f"✅ {name}: {len(df)} videos ({int(df.label.sum())} fake, {int((df.label == 0).sum())} real)")
    except Exception as e:
        print(f"❌ {name}: {e}")

if DFDC_SAMPLE:      add("DFDC sample", X.dfdc_sample)
if FAKEAVCELEB:      add("FakeAVCeleb", lambda: X.fakeavceleb(n_fake=FAKEAVCELEB_FAKES_PER_GROUP))
if FFPP_C40_FOLDER:  add("FF++ c40", lambda: X.ffpp_folder(FFPP_C40_FOLDER, "c40"))
if WHATSAPP_FOLDER:  add("WhatsApp", lambda: X.real_fake_folder(WHATSAPP_FOLDER, "WhatsApp", "whatsapp"))
if KODF_CSV:         add("KoDF", lambda: X.from_csv(KODF_CSV[0], "KoDF", KODF_CSV[1]))
if DFPLATTER_CSV:    add("DF-Platter", lambda: X.from_csv(DFPLATTER_CSV[0], "DF-Platter", DFPLATTER_CSV[1]))

videos = pd.concat(parts, ignore_index=True)
if QUICK_TEST:
    videos = videos.groupby(["dataset", "label"]).head(2).reset_index(drop=True)
display(videos.groupby(["dataset", "method", "label"], dropna=False).size().rename("videos").reset_index())
''')

md("""
## Step 4: cut out the faces
In a draft session, run it with `QUICK_TEST = True` first. Then set it back to `False` and click
**Save Version → Save & Run All (Commit)** so it runs in the background.
If it stops early, run it again with this notebook's own output added as an input: finished
videos are skipped.
""")
code(r'''
import shutil
old = glob.glob("/kaggle/input/notebooks/*/*/extra/extra_manifest.csv")
if old and not os.path.exists("/kaggle/working/extra"):
    print("Copying earlier results from", os.path.dirname(old[0]))
    shutil.copytree(os.path.dirname(old[0]), "/kaggle/working/extra")
done = X.extract_all(videos, "/kaggle/working/extra", n_frames=32, detect_max_side=960)
''')

md("## Step 5: look at a few faces (they should be faces, not background)")
code(r'''
import cv2, matplotlib.pyplot as plt
sample = done[done.faces_saved > 0].groupby("dataset").head(6)
fig, axes = plt.subplots(1, max(len(sample), 1), figsize=(1.8 * max(len(sample), 1), 2.4), squeeze=False)
for ax, (_, r) in zip(axes[0], sample.iterrows()):
    png = sorted(glob.glob(f"/kaggle/working/extra/{r.out}/*.png"))[0]
    ax.imshow(cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title(f"{r.dataset}\n{'fake' if r.label else 'real'}", fontsize=8)
plt.show()
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
