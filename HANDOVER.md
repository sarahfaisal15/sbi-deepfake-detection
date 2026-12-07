# Project Handover: Deepfake Detection with Self-Blended Images (SBI)

**Course:** CS/CE 351 Artificial Intelligence, Habib University (Fall 2026)
**Group 12:** Sarah Faisal (sf10132), Zainab Sadika Bhutto (zb10201), Abdul Rehman (ar09828)
**Instructor / advisor:** Sualeh Ali (sualeh.ali@sse.habib.edu.pk)
**Handover date:** 21 November 2026

This document gives a new assistant (for example Claude Code) everything needed to continue the project. It covers what the project is, how it changed, what has been built, where every file lives, the exact code used so far, and what is left.

---

## 0. How to work with this team (read first)

- The team are **beginner university students**. Explain in very simple words, one step at a time, and wait for a screenshot or "done" before the next step.
- Most work happens in the **Kaggle web UI** (kaggle.com, account `sarahfaisal05`). The students paste code into Kaggle notebook cells, press ▶, and send screenshots back.
- Laptops are weak (no useful GPU). The C: drive is almost full (~11 GB free). Local files live on **`D:\AI-Project`** (Windows, Python 3.12 installed locally).
- Long jobs run as **Kaggle background versions** ("Save Version → Save & Run All (Commit)"), so the students can close their browser.
- **Never re-run the finished notebooks `AI-Project` or `Test-Faces`** ("Save Version" would rerun 3+ hours and overwrite their outputs). Build new notebooks that take their outputs as inputs.
- Before giving code, check it compiles. Prefer short, well-commented cells.

---

## 1. The project in one paragraph

We are building a **deepfake video detector** by replicating **Self-Blended Images (SBI)** (Shiohara & Yamasaki, CVPR 2022). SBI trains a classifier using **only real faces**. It makes "fake" training images by taking a real face, slightly altering a copy (colour, sharpness, small shift or scale), and blending that copy back onto the original inside a soft face-shaped mask. This leaves a subtle **blending seam**, the same kind of artefact real deepfakes have because they also paste a face in. The model learns to spot the seam, so it should generalise to deepfake methods it has never seen.

We train on **FaceForensics++ (FF++) real videos**, test on **FF++ fakes** (same dataset) and on **Celeb-DF v2** (a dataset it never sees), and then:
1. **Compare 5 network architectures** under identical SBI training (loss curves and the reasons behind the differences).
2. **Test robustness to compression**, including real WhatsApp-shared videos.

Both of these were requested by the instructor.

**Input:** a short face video (MP4).
**Output:** a fake probability per video. The model scores 32 frames, each face from 0 (real) to 1 (fake), and the scores are averaged. The main metric is **video-level AUC**.

---

## 2. History: proposal → feedback → pivot

### 2.1 Original proposal (submitted)
The original idea was **"Detecting Deepfake Videos Through Missing Heartbeat Signals"**, using remote photoplethysmography (rPPG):
- extract a pulse signal from 4 face regions with the POS algorithm (Wang et al., IEEE TBME 2017), implemented from scratch
- compute signal-quality and cross-region-consistency features
- classify with a random forest or small 1D-CNN, and fuse with a visual CNN
- inspired by FakeCatcher (Ciftci et al., IEEE TPAMI 2020)
- planned data: FF++ (train), Celeb-DF v2 (unseen test), UBFC-rPPG (pulse check)

The proposal followed the course template: group and title, members, problem, pathway ("Original AI project"), related research, proposed solution, novelty, evaluation plan, and resources. An AI-use disclosure line was included.

### 2.2 Instructor feedback (verbatim)
> "Problem seems appropriate just ensure that you have adequate training data for the WhatsApp videos (which are compressed in many cases) also would love if you guys when built the detector also explore alternate neural network architectures as well and explore which ones might have the best training loss and try to come up with a rationale for this.
>
> Also fyi another group is also using rPPG for a similar task i think, if you can find another model to replicate that would be great because do not want duplicates." (Sualeh Ali)

### 2.3 What we changed
| Feedback | Our response |
| --- | --- |
| Don't duplicate rPPG | Switched to **Self-Blended Images (SBI)**, a different model to replicate |
| Enough compressed / WhatsApp data | Test on FF++ **c40** (heavy compression) and on videos sent through **real WhatsApp**; also train with added compression and compare |
| Explore architectures, loss, rationale | Train **5 backbones** with identical SBI setup: EfficientNet-B4 (paper's), XceptionNet, ResNet-50, MesoNet, Vision Transformer. Compare training and validation loss and AUC, then explain the differences (size, pretraining, CNN vs. transformer, compression robustness) |

Options considered before choosing SBI were MesoNet-only (too simple) and F3-Net (frequency domain). SBI was chosen because it is recent, has official public code, has strong cross-dataset results, and is backbone-agnostic, which makes the architecture comparison natural.

---

## 3. Literature (for the report and presentation)

| Paper | Main idea | Use in our project |
| --- | --- | --- |
| MesoNet, Afchar et al., WIFS 2018 | Small CNN for compressed internet video | Comparison backbone |
| FaceForensics++, Rössler et al., ICCV 2019 | 1,000 YouTube videos faked with 4 tools; XceptionNet baseline | Training data, official splits, Xception baseline |
| Celeb-DF, Li et al., CVPR 2020 | Harder celebrity deepfakes | Unseen test set. Their Table 4: Xception-c23 trained on FF++ gets **99.7%** AUC on FF++ DF but **65.3%** on Celeb-DF; Meso4 gets 54.8% |
| Face X-ray, Li et al., CVPR 2020 | Fakes are blended in, so detect the blending boundary | Key idea behind SBI |
| SBI, Shiohara & Yamasaki, CVPR 2022 | Blend a real face with itself; train on real only | **Method replicated.** EfficientNet-B4 reports **93.18%** video-level AUC on Celeb-DF v2; 32 frames per video at inference |
| FakeCatcher, Ciftci et al., TPAMI 2020; POS, Wang et al., TBME 2017 | rPPG for deepfakes | Original idea, dropped |

Links: SBI paper https://arxiv.org/abs/2204.08376 · Celeb-DF paper https://arxiv.org/abs/1909.12962 · FF++ https://github.com/ondyari/FaceForensics. The official SBI code is on GitHub (repository "SelfBlendedImages" by its first author, user `mapooon`). **Check the exact training hyperparameters there before training**; do not trust the summary below blindly.

SBI training details as we understand them (verify in the paper and official code): EfficientNet-B4 pretrained on ImageNet (AdvProp weights), 380×380 input, batch of real/fake pairs, SAM optimizer, learning rate around 0.001, about 100 epochs, cross-entropy loss, 32 frames per test video averaged. The paper uses RetinaFace for test-time face boxes and dlib 81-point landmarks.

---

## 4. Data

### 4.1 Access (official)
- **FaceForensics++:** access requested through the official Google Form and **approved** (email from the FaceForensics authors, 23 Oct 2026). They provided `download.py` (official download script; EU2 server currently works: `--server EU2`).
- **Celeb-DF v2:** access requested through the official Google Form and **approved instantly** (Google Drive and Baidu links).
- Form details used: affiliation "Department of Computer Science, Dhanani School of Science and Engineering, Habib University", advisor Sualeh Ali, non-commercial research use, no redistribution.
- **Do not redistribute the data** or commit it or `download.py` to a public repository.

### 4.2 Copies we actually use (Kaggle)
| Data | Kaggle dataset | Path inside Kaggle notebooks | Notes |
| --- | --- | --- | --- |
| FF++ c23 | "FaceForensics++ Dataset (C23)" by `xdxd003` (slug `ff-c23`) | `/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23` | 17.92 GB. Folders `original`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter`, `DeepFakeDetection` (1,000 mp4 each) + `csv`. Official filenames (`000.mp4`, `000_003.mp4`), so the official splits apply |
| Celeb-DF v2 | "Celeb DF (v2)" by `reubensuju` (slug `celeb-df-v2`) | `/kaggle/input/datasets/reubensuju/celeb-df-v2` | 10.16 GB. `Celeb-real` (590), `Celeb-synthesis` (5,639), `YouTube-real` (300), `List_of_testing_videos.txt` |

A rejected mirror, `hungle3401/faceforensics`, contains only 400 DeepFakeDetection-style clips and is not the main FF++ set.

The team also has local copies on Sarah's laptop: `D:\AI-Project\FFpp` (100 original + 100 Deepfakes + 100 FaceSwap, c23, from `download.py`) and `D:\AI-Project\Celeb-DF-v2` (full, unzipped) plus the zip.

### 4.3 Official splits
FF++ split JSONs from `https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{train,val,test}.json`, a list of `[a, b]` pairs:
- train 360 pairs = **720** videos, val 70 pairs = **140**, test 70 pairs = **140**
- the fake videos for a pair are `a_b.mp4` and `b_a.mp4`, so there are 140 fakes per method in the test split

Celeb-DF test list: `List_of_testing_videos.txt`, with lines like `1 Celeb-real/id0_0000.mp4`. **In this file 1 = real, 0 = fake** (we convert to label = 1 − value, so 1 = fake). There are 518 test videos: Celeb-real 108, YouTube-real 70, Celeb-synthesis 340.

### 4.4 Dataset breakdown (done)
A local script `dataset_breakdown.py` (in `D:\AI-Project`) produced CSV tables in `D:\AI-Project\breakdown\`, and a Word copy `Dataset_Breakdown.docx`. Key findings:

**Celeb-DF v2:**
- 6,529 videos (890 real, 5,639 fake), so about 6.3 fake videos for every real one
- 22.93 hours, 59 celebrities
- 141 different resolutions, almost all at 30 fps
- median length 11.63 s; **648 videos are shorter than 10 s**; the shortest is 0.03 s, a single frame, probably broken
- the top 5 identities make up 17.48% of videos

**FF++ subset (300 local videos):**
- 25 or 30 fps, median length 15.75 s

**Face check (Haar cascade, 5 frames from 50 videos per dataset):**
- exactly one face found in 81–92% of frames
- no face found in about 0%
- "more than one face" in 8–19% of frames, likely Haar false positives

**Manual audit sheet:** `manual_audit_sheet.csv` lists 60 videos, 20 per person. It is **still to be filled in**.

---

## 5. Environment

- **Kaggle account:** `sarahfaisal05` (phone verified, internet works). Collaborators Zainab and Abdul may need adding (Share → "Can edit") so their own GPU quota (~30 h/week each) can be used.
- **Kaggle image (as of Nov 2026):** Python 3.13.15, OpenCV 4.14.0, **dlib 19.24.6** (preinstalled), torch 2.11.0 (+cpu in CPU sessions; a GPU accelerator must be enabled for CUDA), **timm 1.0.29**. MediaPipe is not installed.
- **Output limit:** about 19.5 GB per notebook in `/kaggle/working`. Draft-session files are lost when the session stops; only committed versions keep output.
- **Input mount paths:** datasets at `/kaggle/input/datasets/<owner>/<slug>/...`, notebook outputs at `/kaggle/input/notebooks/<owner>/<slug>/...`. Use `glob` to locate files robustly.
- **Google Colab / Drive** were tried but the student declined broad Drive permissions; we moved to Kaggle instead.

---

## 6. Work completed (Kaggle notebooks)

### 6.1 `AI-Project` (committed Version 1): training faces ✅
- **Inputs:** FF++ c23 dataset.
- Downloaded the dlib 81-landmark model to `/kaggle/working/lm81.dat` (19.7 MB) from `https://raw.githubusercontent.com/codeniko/shape_predictor_81_face_landmarks/master/shape_predictor_81_face_landmarks.dat`.
- For **all 1,000 FF++ `original` videos**, it sampled 32 evenly spaced frames, detected the face (dlib HOG frontal detector, upsample 1, largest face), predicted 81 landmarks, and cropped with a 0.5 margin.
- **Result:** **31,989 faces, 0 videos without faces.** Runtime 12,372 s (~3.4 h, multiprocessing over all CPU cores).
- **Output:** `faces/original/<video_id>/<frame:04d>.png` and `.npy`, `faces/original_log.csv` (columns `video, faces_saved`), and `lm81.dat`.
- When mounted as input in another notebook: `/kaggle/input/notebooks/sarahfaisal05/ai-project/faces/original` and `/kaggle/input/notebooks/sarahfaisal05/ai-project/lm81.dat`.
- Note: faces were extracted for all 1,000 originals. Use the official split to pick the 720 train, 140 val and 140 test videos.

### 6.2 `Test-Faces` (committed Version 1): test faces ✅
- **Inputs:** FF++ c23, Celeb-DF v2, AI-Project (for `lm81.dat`). Internet on.
- Saved the official FF++ splits to `splits/train.json`, `splits/val.json` and `splits/test.json`.
- Processed **1,078 test videos** with the same 32-frame face pipeline:

| Dataset | Group | Label (1 = fake) | Videos | Faces |
| --- | --- | --- | --- | --- |
| FF++ | Deepfakes | 1 | 140 | 4,474 |
| FF++ | Face2Face | 1 | 140 | 4,480 |
| FF++ | FaceSwap | 1 | 140 | 4,478 |
| FF++ | NeuralTextures | 1 | 140 | 4,480 |
| Celeb-DF | Celeb-real | 0 | 108 | 3,425 |
| Celeb-DF | YouTube-real | 0 | 70 | 2,221 |
| Celeb-DF | Celeb-synthesis | 1 | 340 | 10,843 |

- **Total 34,401 faces, 0 failures.** Runtime 10,404 s (~2.9 h). Output 5.77 GB.
- **Output:** `faces/FF_test/<method>/<a_b>/<frame>.png|.npy`, `faces/celebdf/<folder>/<name>/<frame>.png|.npy`, `faces/test_log.csv` (columns `out, dataset, group, label, faces_saved`; `out` is the path relative to `faces/`), and `splits/*.json`.
- **FF++ real test videos** are not duplicated here. Use `AI-Project/faces/original/<id>` for the 140 test-split originals.
- Kaggle's Output tab preview shows folders as "empty" because it only previews the first 500 files. The data is there (5.77 GB).

### 6.3 `SBI-Blending` (draft, not committed): blending verified ✅
- **Input:** AI-Project output.
- Contains the `self_blend` function (section 7.2), visually verified. The difference image is non-zero only inside the face mask.
- A bug was found and fixed: the first version changed the background when the target was augmented. Now the function returns the (possibly augmented) **target as the real sample**, so real and fake differ only inside the blend area, as in the official code.

---

## 7. Code written so far

### 7.1 Face extraction (used in AI-Project and Test-Faces)
```python
import os, glob, numpy as np, cv2, dlib
LM = (glob.glob("/kaggle/input/notebooks/*/*/lm81.dat") or glob.glob("/kaggle/input/**/lm81.dat", recursive=True))[0]
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(LM)
N_FRAMES = 32

def find_points(rgb):
    faces = detector(rgb, 1)
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda f: f.width() * f.height())   # biggest face
    return np.array([(p.x, p.y) for p in predictor(rgb, face).parts()], dtype=np.float32)  # (81, 2)

def cut_face(rgb, pts, margin=0.5):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - w * margin)); y0 = int(max(0, y0 - h * margin))
    x1 = int(min(rgb.shape[1], x1 + w * margin)); y1 = int(min(rgb.shape[0], y1 + h * margin))
    return rgb[y0:y1, x0:x1], pts - [x0, y0]      # landmarks in crop coordinates

def process_video(video_path, out_dir, n_frames=N_FRAMES):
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
        pts = find_points(rgb)
        if pts is None:
            continue
        face_img, face_pts = cut_face(rgb, pts)
        cv2.imwrite(f"{out_dir}/{i:04d}.png", cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
        np.save(f"{out_dir}/{i:04d}.npy", face_pts)
        saved += 1
    cap.release()
    return saved
# Parallel run: multiprocessing.get_context("fork").Pool(os.cpu_count()).imap_unordered(...)
```
**Saved data format:** PNG crops (RGB saved as BGR by OpenCV; read back with `cv2.imread` then `cv2.cvtColor(..., COLOR_BGR2RGB)`), plus a `.npy` float32 array of shape (81, 2) holding x, y in crop pixel coordinates. Points 0–67 are the standard dlib 68; 68–80 are forehead points.

### 7.2 Self-blending (SBI fake generator, verified)
```python
import random, numpy as np, cv2

def self_blend(img, pts):
    """img: RGB uint8 crop, pts: (81,2). Returns (real, fake, mask).
    real and fake differ ONLY inside the blended face area."""
    H, W = img.shape[:2]
    face = min(H, W)
    if random.random() < 0.25:          # sometimes drop forehead points (as in the paper)
        pts = pts[:68]
    mask = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts.astype(np.int32)), 1.0)
    k = max(3, int(face * random.uniform(0.02, 0.08))) | 1
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.erode(mask, kernel) if random.random() < 0.5 else cv2.dilate(mask, kernel)
    for _ in range(2):                  # soft edge
        b = max(3, int(face * random.uniform(0.05, 0.2))) | 1
        mask = cv2.GaussianBlur(mask, (b, b), 0)
    mask = mask / max(mask.max(), 1e-6)
    mask *= random.choice([0.25, 0.5, 0.75, 1, 1, 1])   # blend ratio

    def change(x):                      # colour / brightness / blur-or-sharpen
        x = x * random.uniform(0.9, 1.1) + random.uniform(-15, 15)
        x = x + np.random.uniform(-15, 15, 3)
        if random.random() < 0.5:
            s = random.uniform(0.5, 0.9)
            x = cv2.resize(cv2.resize(x, (max(1, int(W * s)), max(1, int(H * s)))), (W, H))
        else:
            x = cv2.filter2D(x, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32))
        return x

    target = img.astype(np.float32)
    source = target.copy()
    if random.random() < 0.5:
        source = change(source)
    else:
        target = change(target)
    sc = random.uniform(0.95, 1.05)     # small resize + shift of the source
    tx, ty = random.uniform(-0.03, 0.03) * W, random.uniform(-0.03, 0.03) * H
    M = np.float32([[sc, 0, (1 - sc) * W / 2 + tx], [0, sc, (1 - sc) * H / 2 + ty]])
    source = cv2.warpAffine(source, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    m = mask[..., None]
    fake = m * source + (1 - m) * target
    to8 = lambda x: np.clip(x, 0, 255).astype(np.uint8)
    return to8(target), to8(fake), mask
```
This is a **simplified re-implementation**. Compare it with the official SBI code: the official version uses albumentations transforms, random elastic mask deformation, landmark-based hull variants, and a specific crop/resize to 380. Document any differences in the report.

---

## 8. Other deliverables already made

- **Proposal** (submitted, rPPG version): a 1–2 page PDF in the course format.
- **Dataset breakdown document** (Claude Doc + `D:\AI-Project\breakdown\Dataset_Breakdown.docx`). It describes the original rPPG-era framing and the face-check results. The manual audit section is still to fill in.
- **Progress presentation** (Claude Slides deck, 11 slides, lavender doodle style). Covers the problem, input/output, literature review, how SBI works (with our blending figure), data, data status, models explored, response to feedback, next steps and close. Speaker notes contain a script per member (Sarah: problem, I/O, data; Zainab: literature, SBI method; Abdul: models, feedback, next steps) and a Q&A prep list.

---

## 9. Status checklist

| Item | Status |
| --- | --- |
| Datasets accessed (FF++, Celeb-DF) | ✅ Done |
| Dataset breakdown | ✅ Done (manual audit still to fill) |
| Training faces (1,000 FF++ originals, 31,989 faces) | ✅ Done |
| Test faces (1,078 videos, 34,401 faces) + official splits | ✅ Done |
| SBI blending function | ✅ Done, visually verified |
| Progress presentation | ✅ Drafted |
| Training pipeline (dataset loader, model, loop, checkpoints) | ✅ Written: `src/dataset.py`, `src/models.py`, `src/train.py`, `notebooks/04_sbi_train.ipynb` (tested on dummy data, not yet run on Kaggle) |
| EfficientNet-B4 SBI training + Celeb-DF evaluation | ⬜ **Next**: import `04_sbi_train.ipynb` into Kaggle as `SBI-Train`, run the speed test, then commit |
| Evaluation script (frame → video AUC; per method; per dataset) | ✅ Written: `src/evaluate.py`, `notebooks/05_sbi_evaluate.ipynb` (SBI-Eval) + `src/extra_sets.py`, `notebooks/06_extra_faces.ipynb` (Extra-Faces: DFDC sample, FakeAVCeleb, KoDF, DF-Platter, c40, WhatsApp). Tested on dummy data; see `docs/EVALUATION_GUIDE.md` |
| Other backbones: XceptionNet, ResNet-50, MesoNet, ViT | ⬜ |
| Loss-curve comparison + rationale | ⬜ |
| FF++ c40 test videos (download, extract faces) | ⬜ |
| Real WhatsApp test set (~30 videos round-tripped through WhatsApp) | ⬜ |
| Compression-augmented SBI training + comparison | ⬜ |
| Manual audit (60 videos) | ⬜ |
| Final report + demo | ⬜ |

---

## 10. What is left, in detail

### 10.1 Training notebook (`SBI-Train`), the next step

> **Status (21 Nov 2026):** built as `notebooks/04_sbi_train.ipynb` using `src/`. Settings were checked against the official code
> (`src/train_sbi.py`, `src/model.py`, `configs/sbi/base.json`): batch 32 = 16 real + 16 fake, 8 frames per video, SAM (rho 0.05) with SGD
> lr 0.001 momentum 0.9 and no weight decay, cross-entropy, 100 epochs with linear lr decay over the last 25%, input 380, seed 5.
> Our additions: fp16 mixed precision, both T4 GPUs (DataParallel), a 20-step speed test that picks the number of epochs that fit in 11 h,
> and a time guard. Outputs go to `/kaggle/working/sbi_efficientnet/` (`log.csv`, `steps.csv`, `best.pth`, `last.pth`, `config.json`).
> `dataset.FaceDataset` crops test faces exactly like validation, for the evaluation step.
1. Create a new Kaggle notebook. Add inputs **AI-Project** and **Test-Faces**. Set **Accelerator → GPU** (T4 ×2 or P100). Turn internet on (needed for pretrained weights from timm / Hugging Face).
2. **Dataset class:**
   - Use the train-split video ids from `splits/train.json` (720 videos) to list `faces/original/<id>/*.png`.
   - Each item loads one face and its points, runs `self_blend`, then crops both real and fake around the landmarks with a small random margin, resizes to 380×380 and normalises with the backbone's timm data config.
   - Return the pair (real label 0, fake label 1). Batch = N real + N fake.
   - Use 4 workers (Kaggle has 4 CPUs).
3. **Validation:** the 140 val-split originals with SBI fakes (deterministic seed), as in the official code, giving a validation loss and AUC each epoch.
4. **Model:** `timm.create_model("tf_efficientnet_b4.ap_in1k", pretrained=True, num_classes=2)` (verify the name exists in timm 1.0.29: `timm.list_models("tf_efficientnet_b4*", pretrained=True)`).
5. **Optimiser:** SAM with SGD base, lr around 0.001 (check the official code), cross-entropy loss, mixed precision.
6. **Budget:** Kaggle gives ~30 GPU h/week per account, and a commit can run for at most 12 h. The paper's 100 epochs will not fit; plan fewer epochs and/or fewer frames per video per epoch. **First run a speed test** (e.g. 20 steps) to measure seconds per step, then choose epochs. Save a checkpoint every epoch to `/kaggle/working` and log train/val loss and AUC to a CSV, which the loss-curve comparison needs.
7. Run as a committed version so the students can close the browser.

### 10.2 Evaluation script

> **Status (27 Nov 2026):** built. `notebooks/05_sbi_evaluate.ipynb` (Kaggle name SBI-Eval) takes any training notebook's output (`<model folder>/best.pth`), scores 32 faces per video, and writes `results_table.csv`, `results_summary.png`, `video_scores.csv`, failure-analysis tables by quality / method / ethnicity / gender / skin tone, and the worst mistakes. Extra test sets come from `notebooks/06_extra_faces.ipynb` (CPU). Step-by-step: `docs/EVALUATION_GUIDE.md`.

- For each test video folder (FF++ test originals from AI-Project + FF++ fakes + Celeb-DF from Test-Faces), crop and resize the faces the same way as training (no blending) and get P(fake) per frame.
- Average over the frames, giving one video score.
- Report video-level AUC for: FF++ per method (each of the 4 fake methods against the 140 real test videos), FF++ overall, and **Celeb-DF** (518 videos). Also give accuracy at 0.5 and AP if useful.
- Save the per-video scores CSV for every model.
- Compare with the paper (Celeb-DF 93.18% with EfficientNet-B4).

### 10.3 Architecture comparison (instructor request)
- Same data, same SBI generator, same epochs and optimiser where sensible:
  - EfficientNet-B4: `tf_efficientnet_b4.ap_in1k`
  - XceptionNet: timm `legacy_xception` or `xception41`; check what is available
  - ResNet-50: `resnet50`
  - MesoNet: Meso4 or MesoInception4, **implemented from scratch** in PyTorch, input 256
  - ViT: e.g. `vit_base_patch16_224`, input 224
- Plot training and validation loss curves of all five on one graph, plus a table of parameters, training time per epoch, best validation loss, and FF++/Celeb-DF AUC.
- Write the rationale: pretraining, capacity and overfitting, receptive field vs. global attention, input resolution, compression sensitivity.
- Split the GPU work across the three Kaggle accounts.

### 10.4 Compression / WhatsApp (instructor request)
- **FF++ c40:** not in the Kaggle mirror. In a Kaggle notebook with internet, upload `download.py` (Sarah has it locally in `D:\AI-Project`; it is not public) and run it for the **test split only** of `original`, `Deepfakes`, `Face2Face`, `FaceSwap` and `NeuralTextures` at `-c c40 --server EU2`. The script downloads the first N files, not specific ids, so download the needed ids by editing the file list or downloading all 1,000 per method; c40 files are small. Then extract faces with the same pipeline.
- **Real WhatsApp set:** about 30 real and 30 fake test videos sent between phones on WhatsApp and saved back. Upload them as a private Kaggle dataset, extract faces, and evaluate.
- **Compression training:** add a JPEG / H.264-like compression augmentation to the SBI generator (e.g. random JPEG quality 30–90 on both the real and fake sample) and retrain the best backbone. Compare c23 vs. c40 vs. WhatsApp AUC with and without the augmentation.

### 10.5 Remaining smaller items
- Manual audit sheet (60 videos; each member fills in 20) → put the counts in the breakdown document.
- Final report (literature, method, data, experiments, results, discussion, limitations, AI-use disclosure).
- Demo: e.g. a Gradio app (upload video → 32 frames → face crops → model → "Real/Fake, xx%"), runnable on Kaggle or Hugging Face Spaces.

### 10.6 Known caveats
- We use the dlib HOG detector for face boxes; the paper uses RetinaFace at test time. This could cost a little AUC, so mention it in the report.
- Some Celeb-DF clips are very short or broken (one is 0.03 s). Per-video face counts are in `test_log.csv`, and all test videos had at least one face.
- The "more than one face" rate in the Haar check suggests some frames contain several faces. The extraction picks the largest face.
- Celeb-DF is imbalanced (about 6.3 fakes per real video), so use AUC, not plain accuracy.

---

## 11. GitHub repository (recommended)

Yes: create a **private** GitHub repo for the **code and documents only**. Suggested layout:

```
deepfake-sbi/
├── README.md                 # project summary, how to run on Kaggle
├── HANDOVER.md               # this file
├── notebooks/                # Kaggle notebooks downloaded as .ipynb (File → Download)
│   ├── 01_train_faces.ipynb  # AI-Project
│   ├── 02_test_faces.ipynb   # Test-Faces
│   ├── 03_sbi_blending.ipynb # SBI-Blending
│   └── 04_sbi_train.ipynb    # next
├── src/
│   ├── faces.py              # find_points, cut_face, process_video
│   ├── sbi.py                # self_blend
│   ├── dataset.py            # training/validation datasets
│   ├── models.py             # backbone factory + MesoNet
│   ├── train.py
│   └── evaluate.py
├── scripts/dataset_breakdown.py
├── results/                  # small CSVs, loss curves, figures (no data)
├── docs/                     # proposal, breakdown, presentation exports
└── .gitignore
```

**Never commit:** any video, face crops, `.npy` files, model checkpoints larger than ~50 MB, `lm81.dat`, `download.py`, or Kaggle API keys (`kaggle.json`). Example `.gitignore`:

```
*.mp4
*.zip
*.png
!results/**/*.png
!docs/**/*.png
*.npy
*.pth
*.pt
*.dat
download.py
kaggle.json
FFpp/
Celeb-DF-v2/
breakdown/manual_audit_sheet.csv
```

The datasets' licences forbid redistribution, so keep the repo private (or public with no data), and cite both datasets.

Workflow suggestion: write code in `src/`, push to GitHub, then in Kaggle either paste cells or `pip install` / `git clone` the repo in the notebook (a private repo needs a token stored as a Kaggle Secret). Download each finished Kaggle notebook (.ipynb) into `notebooks/` and commit it.
