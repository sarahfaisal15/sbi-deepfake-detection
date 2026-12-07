# How to run the evaluation (SBI-Eval) on Kaggle

Two notebooks:

| File | Kaggle name | What it does | Accelerator |
|---|---|---|---|
| `notebooks/05_sbi_evaluate.ipynb` | **SBI-Eval** | Scores every test video with a trained model, makes the AUC table, the summary picture and the failure tables | GPU T4 x2 (about 15 min) |
| `notebooks/06_extra_faces.ipynb` | **Extra-Faces** | Cuts out faces for new test sets (DFDC sample, FakeAVCeleb, KoDF, DF-Platter, FF++ c40, WhatsApp) | **None (CPU)** |

Both are made from the `src/` files by `scripts/build_eval_notebook.py` and
`scripts/build_extra_notebook.py`. If you change `src/`, run those scripts again to update the notebooks.

## A. First result, after SBI-Train-2 finishes

1. Open **SBI-Train-2** on Kaggle and check that the version "EffNet-B4 SBI v2" has finished and its Output has
   `sbi_efficientnet/best.pth` and `log.csv`.
2. On kaggle.com click **Create → New Notebook**. Then **File → Import Notebook** and upload
   `D:\sbi-deepfake-detection\notebooks\05_sbi_evaluate.ipynb`. Rename the notebook to **SBI-Eval**.
3. In the right-hand panel: **Add Input → Your Work → Notebooks**, and add **SBI-Train-2** (not the old SBI-Train, which was trained before the 2-GPU bug fix),
   **AI-Project** and **Test-Faces**. (Later: also **Extra-Faces**.)
4. **Session options → Accelerator → GPU T4 x2.** Internet can stay off.
5. In the Step 1 cell, set `QUICK_TEST = True`. Press **Run All**. It takes about 2 minutes.
   Check that Step 1 shows only ✅ and that the last cell lists the saved files. (With QUICK_TEST the
   AUC numbers mean nothing, there are only 5 videos per group.)
6. Set `QUICK_TEST = False` again. Click **Save Version → Save & Run All (Commit)**.
   This runs the full evaluation in the background, about 15 to 20 minutes.
7. **Stop the draft session** (the ⏻ button at the top) so it doesn't use more GPU hours.
8. When the version has finished, open it (**Output** tab, or the notebook's Version view). The
   picture under **Step 6** (`results_summary.png`) and the table above it are the screenshot for sir.

What the numbers mean:
- **Celeb-DF AUC near 93.18%** (within about 5 points): the replication works.
- **Much lower**: something is different from the paper (see HANDOVER 10.6: dlib vs RetinaFace,
  simplified blending, fewer epochs). Look at the Step 8 picture of the worst mistakes first.

## B. The new test sets (CPU only, no GPU hours)

1. **Create → New Notebook → File → Import Notebook**, upload `notebooks\06_extra_faces.ipynb`,
   rename it **Extra-Faces**.
2. Add inputs: **AI-Project**, **Test-Faces**, and **Add Input → Competitions → Deepfake Detection
   Challenge** (accept the competition rules when asked). Add other datasets when you have them.
3. **Accelerator → None.**
4. In Step 1 switch on the sets you added (DFDC is on by default). Set `QUICK_TEST = True`, Run All,
   check that the Step 5 pictures are faces.
5. Set `QUICK_TEST = False`, **Save Version → Save & Run All (Commit)**. 400 DFDC videos take
   roughly 1 to 2 hours.
6. In SBI-Eval, **Add Input → Extra-Faces**, and run SBI-Eval again. Videos already scored are not
   scored again if you also add the earlier SBI-Eval version as an input.

Adding ethnicity for FF++ / Celeb-DF later: make a CSV with a `video` column (the same names as in
`test_videos.csv`, e.g. `celebdf/Celeb-synthesis/id0_id1_0000`) and an `ethnicity` column, upload it
as a Kaggle dataset, and put its path in `ATTRIBUTES_CSV` in Step 1.

## C. Other models and the voting ensemble

- For Xception, ResNet-50, MesoNet or ViT, add that model's training notebook as an input and set
  `MODEL_FOLDER` (e.g. `sbi_xception`). Nothing else changes: the model type, input size and
  normalisation are read from the checkpoint.
- Voting ensemble: in Step 9, list each model's `video_scores.csv`. It needs no GPU.

## Output files (in `eval_<model>/`)

| File | What it has |
|---|---|
| `results_table.csv` | AUC (%) with 95% interval, AP, accuracy, missed fakes, false alarms, paper AUC |
| `results_summary.png` | the screenshot: AUC per test set vs the paper, and the loss curves |
| `video_scores.csv` | one row per video: label, dataset, method, quality, score (mean P(fake)) |
| `frame_scores.csv` | one row per face, used to skip re-scoring |
| `breakdown_by_<column>.csv` | failure analysis by quality, method, ethnicity, gender, skin tone |
| `hardest_videos.csv/.png` | the worst mistakes, to look for patterns |
| `roc_curves.png` | ROC curve per test set |
