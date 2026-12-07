# Deepfake Detection with Self-Blended Images (SBI)

Course project for **CS/CE 351 Artificial Intelligence**, Habib University (Fall 2026).

**Group 12**

| Name | ID |
| --- | --- |
| Sarah Faisal | sf10132 |
| Zainab Sadika Bhutto | zb10201 |
| Abdul Rehman | ar09828 |

Instructor: Sualeh Ali

## What this project does

We build a **deepfake video detector** by replicating **Self-Blended Images (SBI)**
(Shiohara & Yamasaki, CVPR 2022).

SBI trains a classifier using **only real faces**. To make "fake" training images, it takes a
real face, changes a copy of it slightly (colour, sharpness, a small shift or zoom), and blends
that copy back onto the original inside a soft face-shaped mask. This leaves a faint
**blending seam**, the same kind of mark real deepfakes leave because they also paste a face in.
The model learns to spot the seam, so it should work on deepfake methods it has never seen.

- **Input:** a short face video (MP4).
- **Output:** the probability that the video is fake. We score 32 frames (one face each,
  0 = real, 1 = fake) and average them.
- **Main metric:** video-level AUC.

We train on **FaceForensics++ (FF++)** real videos and test on FF++ fakes and on **Celeb-DF v2**,
a dataset the model never sees during training. As our instructor asked, we also:

1. compare **5 network architectures** (EfficientNet-B4, XceptionNet, ResNet-50, MesoNet,
   Vision Transformer) trained the same way, and explain the differences in their loss curves;
2. test how well the detector copes with **compression**, including real WhatsApp-shared videos.

See [HANDOVER.md](HANDOVER.md) for the full history, data details and full project notes.

## Folder layout

```
README.md         this file
HANDOVER.md       full project notes
notebooks/        Kaggle notebooks, downloaded as .ipynb
src/
  faces.py        find the face in video frames, crop it, save landmarks
  sbi.py          self_blend(): makes an SBI fake from a real face
  dataset.py      training / validation / test datasets
  models.py       the 5 backbones (MesoNet from scratch)
  train.py        SBI training loop (SAM, speed test, checkpoints)
  evaluate.py     frame scores -> video AUC, 95% intervals, per-method breakdown
  extra_sets.py   face extraction for extra test sets (WhatsApp, DFDC, c40, ...)
  fairness.py     per-group AUC with 95% intervals (for datasets with group labels)
scripts/          small helper scripts (e.g. dataset_breakdown.py)
results/          small CSVs, loss curves and figures (no data)
docs/             dataset breakdown, evaluation guide, final IEEE report, final slides
```

**This repo holds code and documents only.** It never contains videos, face crops, `.npy`
files, model checkpoints, `lm81.dat`, `download.py` or `kaggle.json`. The `.gitignore`
blocks these. The dataset licences forbid sharing the data, so keep the repo private.

## Results

Video-level AUC (%) after 30 epochs of SBI training. Celeb-DF is never seen during training.

| Model | Celeb-DF (unseen) | FF++ c23, all 4 methods |
| --- | --- | --- |
| **EfficientNet-B4** | **89.81** | **87.88** |
| ViT-B/16 | 83.50 | 76.22 |
| Xception | 80.48 | 87.40 |
| ResNet-50 | 69.49 | 78.21 |
| MesoNet | 69.40 | 65.77 |
| SBI paper (EfficientNet-B4, 100 epochs) | 93.18 | 99.64 (raw videos) |

- EfficientNet-B4 came within 3.4 points of the paper on Celeb-DF.
- Rewriting our blending code to follow the paper's code raised Celeb-DF AUC from 73.7 to 89.3.
- No voting ensemble beat EfficientNet-B4 alone (best: top-3 mean, 89.53).
- After sending 60 Celeb-DF videos through WhatsApp, EfficientNet-B4's AUC went from 93.0 to 91.4.

The full write-up is the final report in `docs/` (IEEE format).

## How to run it on Kaggle

All heavy work runs in Kaggle notebooks (account `sarahfaisal05`), because our laptops have no
useful GPU.

1. **Data.** Add these Kaggle datasets as notebook inputs:
   - FF++ c23: `xdxd003/ff-c23`
   - Celeb-DF v2: `reubensuju/celeb-df-v2`
2. **Face extraction (done).** The notebooks `AI-Project` (training faces) and `Test-Faces`
   (test faces) already ran. Do **not** re-run them, because that takes 3+ hours and
   overwrites their output. New notebooks use them as inputs instead:
   - `/kaggle/input/notebooks/sarahfaisal05/ai-project/faces/original`
   - `/kaggle/input/notebooks/sarahfaisal05/test-faces/faces/...`
3. **Use the code in `src/`.** Either paste the functions into notebook cells, or clone this
   repo inside the notebook. Because the repo is private, store a GitHub token as a Kaggle
   Secret (Add-ons → Secrets) called `GITHUB_TOKEN`, then run:

   ```python
   from kaggle_secrets import UserSecretsClient
   token = UserSecretsClient().get_secret("GITHUB_TOKEN")
   !git clone https://{token}@github.com/sarah404-debug/sbi-deepfake-detection.git
   import sys; sys.path.append("sbi-deepfake-detection")
   from src.faces import process_video
   from src.sbi import self_blend
   ```
4. **Training.** Turn on a GPU (Settings → Accelerator) and internet, then run as a committed
   version (Save Version → Save & Run All) so you can close the browser.
5. **Save results.** Download each finished notebook (File → Download notebook) into
   `notebooks/`, and put small result CSVs and plots in `results/`.

## Data and citations

- FaceForensics++: Rössler et al., ICCV 2019. https://github.com/ondyari/FaceForensics
- Celeb-DF v2: Li et al., CVPR 2020. https://arxiv.org/abs/1909.12962
- SBI: Shiohara & Yamasaki, CVPR 2022. https://arxiv.org/abs/2204.08376

Both datasets were obtained through their official access forms for non-commercial research.
