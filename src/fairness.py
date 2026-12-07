"""Extra test sets with different ethnicities, and AUC per ethnic group.

Datasets (see the "diverse test sets" doc for how to get each one):
  - FakeAVCeleb: has a `race` and `gender` column in meta_data.csv, so we can
    report AUC per group inside one dataset (the main result for the instructor).
  - DFDC: no ethnicity in metadata.json. Group labels can come from the A-DFDC
    annotations (DeepFakeAnnotations, CC BY-SA 4.0), which also cover FF++ and Celeb-DF.
  - KoDF (all Korean) and DF-Platter (all Indian): one group each, so they are
    compared as whole datasets.

Labels: 1 = fake, like the rest of the project.
Our detector only looks at faces, so a FakeAVCeleb video with a REAL face and a
FAKE voice (RealVideo-FakeAudio) counts as REAL here.
"""
import json
import os

import numpy as np
import pandas as pd


# ---------- building the video lists ----------

def fakeavceleb_list(root):
    """Return a DataFrame: video_path, label, group (race), gender, method, category.

    root = the folder that holds meta_data.csv (e.g. .../FakeAVCeleb_v1.2).
    The column names below are the ones used by the official release; print
    df.columns first and adjust if your copy differs.
    """
    md = pd.read_csv(os.path.join(root, "meta_data.csv"))
    md.columns = [c.strip() for c in md.columns]
    # `path` looks like "FakeAVCeleb/RealVideo-RealAudio/African/men/id00076"; the
    # first part is the top folder name, so drop it and join the rest under root.
    def full_path(r):
        rel = str(r["path"]).replace("\\", "/").split("/", 1)[-1]
        return os.path.join(root, rel, r["filename"])

    df = pd.DataFrame({
        "video_path": md.apply(full_path, axis=1),
        "label": md["type"].str.startswith("FakeVideo").astype(int),
        "group": md["race"],
        "gender": md["gender"],
        "method": md["method"],
        "category": md["type"],
    })
    return df


def dfdc_list(folder):
    """Videos + labels from a DFDC folder with metadata.json (e.g. train_sample_videos)."""
    with open(os.path.join(folder, "metadata.json")) as f:
        meta = json.load(f)
    rows = [{"video_path": os.path.join(folder, name),
             "label": int(info["label"] == "FAKE"),
             "original": info.get("original")} for name, info in meta.items()]
    return pd.DataFrame(rows)


def balanced_sample(df, group_col="group", n_real=None, n_fake=100, seed=0):
    """Keep every real video (or n_real per group) and n_fake fakes per group.

    FakeAVCeleb has ~500 real and ~19,500 fake videos; extracting faces from all
    of them would take days on Kaggle, so sample the fakes evenly per group.
    """
    parts = []
    for _, g in df.groupby(group_col):
        real, fake = g[g.label == 0], g[g.label == 1]
        if n_real is not None:
            real = real.sample(min(n_real, len(real)), random_state=seed)
        fake = fake.sample(min(n_fake, len(fake)), random_state=seed)
        parts += [real, fake]
    return pd.concat(parts).reset_index(drop=True)


# ---------- AUC per group ----------

def auc_with_ci(labels, scores, n_boot=1000, seed=0):
    """AUC plus a 95% bootstrap interval (groups are small, so show the uncertainty)."""
    from sklearn.metrics import roc_auc_score
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(set(labels)) < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(labels, scores)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(labels), len(labels))
        if len(set(labels[i])) == 2:
            boots.append(roc_auc_score(labels[i], scores[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def group_auc_table(df, group_col="group", score_col="score"):
    """One row per group: n_real, n_fake, AUC, 95% CI. Last row = all videos.

    df needs columns: label (1 = fake), score (video P(fake)), and group_col.
    """
    rows = []
    for name, g in list(df.groupby(group_col)) + [("ALL", df)]:
        auc, lo, hi = auc_with_ci(g["label"], g[score_col])
        rows.append({group_col: name,
                     "n_real": int((g.label == 0).sum()),
                     "n_fake": int((g.label == 1).sum()),
                     "AUC": round(auc, 4), "CI_low": round(lo, 4), "CI_high": round(hi, 4)})
    out = pd.DataFrame(rows)
    per_group = out[out[group_col] != "ALL"]["AUC"]
    print(f"Gap between best and worst {group_col}: {per_group.max() - per_group.min():.4f}")
    return out
