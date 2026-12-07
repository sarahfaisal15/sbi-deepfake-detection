"""Evaluation: frame scores -> video scores -> AUC, plus failure analysis.

Works for ANY trained model from train.py (EfficientNet-B4, Xception, ResNet-50, MesoNet,
ViT): the backbone name, input size and normalisation are read from the checkpoint.
It also works for a voting ensemble, because everything after scoring only needs a
per-video CSV with a `score` column.

The 4 steps (see HANDOVER.md section 10.2):
  1. test_manifest()   one row per test video: where its faces are, label, dataset,
                       method, quality, and (if known) ethnicity / gender / skin tone.
  2. score_frames()    P(fake) for every face (frame). Cached to CSV, so a re-run or
                       a second model never re-scores what is already done.
  3. video_scores()    average the frames of each video -> one score per video.
  4. results_table(), breakdown(), hardest_videos(), results_figure()

Labels: 1 = fake, 0 = real, everywhere.
Celeb-DF: in List_of_testing_videos.txt 1 = real and 0 = fake. Test-Faces already
converted it, so test_log.csv uses 1 = fake.

Test sets
  - built in:  FF++ c23 test split (140 real + 4 x 140 fake) and Celeb-DF v2 (518).
  - plug-ins:  any folder made by the Extra-Faces notebook (05_extra_faces.ipynb):
               DFDC sample, FakeAVCeleb, KoDF, DF-Platter, FF++ c40, WhatsApp, ...
               Each has an `extra_manifest.csv`; test_manifest() picks them all up.
  - attributes: attach_attributes() adds ethnicity etc. from any CSV
               (for example converted A-DFDC labels for FF++ / Celeb-DF).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

# Published SBI results (Shiohara & Yamasaki, CVPR 2022, EfficientNet-B4 + SBIs, video-level AUC %),
# checked against the arXiv PDF (2204.08376v1):
#   Table 1 (cross-dataset): CDF 93.18, DFD 97.56, DFDC 72.42, DFDCP 86.15, FFIW 84.83
#   Table 2 (FF++):          DF 99.99, F2F 99.88, FS 99.91, NT 98.79, all four 99.64
# Two caveats for the report:
#   - the paper evaluates FF++ on the RAW (uncompressed) videos (section 4.4); ours are c23,
#     which is a little harder, so a small gap on FF++ is expected.
#   - the paper's DFDC number is on the full DFDC test set; ours is the 400-video Kaggle sample.
PAPER_AUC = {
    "Celeb-DF": 93.18,
    "DFD": 97.56,
    "DFDC": 72.42,
    "DFDCP": 86.15,
    "FFIW": 84.83,
    "FF++ c23: Deepfakes": 99.99,
    "FF++ c23: Face2Face": 99.88,
    "FF++ c23: FaceSwap": 99.91,
    "FF++ c23: NeuralTextures": 98.79,
    "FF++ (all 4 methods)": 99.64,
}

# Columns that a breakdown can use, when they exist and are not all empty.
ATTRIBUTE_COLUMNS = ["quality", "method", "ethnicity", "gender", "skin_tone", "age"]


# ========================================================================================
# 1. Which videos to test
# ========================================================================================
def _find(pattern, deep=True):
    """All matches of a path pattern among the Kaggle inputs (notebook outputs first).
    deep=False skips the slow search through every input file."""
    hits = (glob.glob(f"/kaggle/input/notebooks/*/*/{pattern}")
            or glob.glob(f"/kaggle/input/*/{pattern}")
            or glob.glob(f"/kaggle/input/*/*/{pattern}")
            or (deep and glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)) or [])
    return sorted(hits)


def ffpp_celebdf_manifest(test_faces_root=None, ffpp_real_root=None, split_json=None):
    """FF++ c23 test split and Celeb-DF test list, from the Test-Faces and AI-Project outputs.

    test_faces_root: the `faces` folder of Test-Faces (holds test_log.csv)
    ffpp_real_root:  `faces/original` of AI-Project (the real FF++ videos)
    split_json:      splits/test.json (from Test-Faces)
    """
    if test_faces_root is None:
        logs = _find("faces/test_log.csv")
        if not logs:
            raise FileNotFoundError("faces/test_log.csv not found: add the Test-Faces notebook as an input.")
        test_faces_root = os.path.dirname(logs[0])
    if ffpp_real_root is None:
        hits = _find("faces/original")
        if not hits:
            raise FileNotFoundError("faces/original not found: add the AI-Project notebook as an input.")
        ffpp_real_root = hits[0]
    if split_json is None:
        hits = _find("splits/test.json")
        if not hits:
            raise FileNotFoundError("splits/test.json not found: add the Test-Faces notebook as an input.")
        split_json = hits[0]

    log = pd.read_csv(os.path.join(test_faces_root, "test_log.csv"))
    rows = pd.DataFrame({
        "video": log["out"],
        "dataset": log["dataset"].replace({"FF": "FF++", "CelebDF": "Celeb-DF"}),
        "method": log["group"],
        "label": log["label"].astype(int),
        "face_dir": [os.path.join(test_faces_root, o) for o in log["out"]],
        "quality": "c23",
    })
    # Celeb-DF has no c23 / c40 versions; leave its quality empty.
    rows.loc[rows.dataset != "FF++", "quality"] = None

    with open(split_json) as f:
        real_ids = sorted({v for pair in json.load(f) for v in pair})  # 140 videos
    real = pd.DataFrame({
        "video": [f"FF_test/original/{v}" for v in real_ids],
        "dataset": "FF++",
        "method": "real",
        "label": 0,
        "face_dir": [os.path.join(ffpp_real_root, v) for v in real_ids],
        "quality": "c23",
    })
    return pd.concat([real, rows], ignore_index=True)


def extra_manifests():
    """Every extra test set made by the Extra-Faces notebook (DFDC, FakeAVCeleb, ...).

    Each `extra_manifest.csv` has at least: out, dataset, label, and optionally method,
    quality, ethnicity, gender, skin_tone, faces_saved. `out` is relative to the folder
    the CSV is in.
    """
    parts = []
    for csv_path in sorted(set(_find("extra/extra_manifest.csv", deep=False) + _find("extra_manifest.csv", deep=False))):
        df = pd.read_csv(csv_path)
        root = os.path.dirname(csv_path)
        df["video"] = "extra/" + df["out"].astype(str)   # out = "<dataset>/<video name>"
        df["face_dir"] = [os.path.join(root, o) for o in df["out"]]
        print(f"Extra test set: {csv_path} ({len(df)} videos: "
              + ", ".join(f"{k} {v}" for k, v in df.dataset.value_counts().items()) + ")")
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates("video")


def test_manifest(include_extra=True, only=None, max_per_group=None, seed=0):
    """One row per test video: video, dataset, method, label, face_dir, quality, ...

    only: list of dataset names to keep (e.g. ["FF++", "Celeb-DF"]); None = all.
    max_per_group: e.g. 5 for a quick test (5 videos per dataset/method/label).
    """
    df = ffpp_celebdf_manifest()
    if include_extra:
        extra = extra_manifests()
        if len(extra):
            df = pd.concat([df, extra], ignore_index=True)
    for c in ATTRIBUTE_COLUMNS:
        if c not in df:
            df[c] = None
    if "faces_saved" in df:  # drop videos where no face was found
        df = df[df["faces_saved"].fillna(1) > 0]
    if only:
        df = df[df["dataset"].isin(only)]
    if max_per_group:
        df = (df.sample(frac=1, random_state=seed)
                .groupby(["dataset", "method", "label"], dropna=False).head(max_per_group))
    return df.reset_index(drop=True)


def attach_attributes(manifest, csv_path, key="video", columns=None):
    """Add ethnicity / gender / skin tone / ... from a CSV to the manifest.

    The CSV needs a column matching `key` in the manifest (by default `video`, e.g.
    "celebdf/Celeb-synthesis/id0_id1_0000" or "FF_test/original/000") and one or more
    attribute columns (ethnicity, gender, skin_tone, age). Existing values are kept
    where the CSV has none.
    """
    att = pd.read_csv(csv_path)
    columns = columns or [c for c in att.columns if c != key]
    merged = manifest.merge(att[[key] + columns], on=key, how="left", suffixes=("", "_new"))
    for c in columns:
        if c + "_new" in merged:
            merged[c] = merged[c + "_new"].combine_first(merged[c])
            merged = merged.drop(columns=c + "_new")
    found = merged[columns[0]].notna().sum()
    print(f"attach_attributes: {found} of {len(merged)} videos got a '{columns[0]}' value")
    return merged


# ========================================================================================
# 2. Scoring frames
# ========================================================================================
def load_detector(ckpt_path, device=None):
    """Load a checkpoint saved by train.py. Returns (net, info).

    info has: model (backbone name), size, mean, std, epoch, best (val AUC / loss).
    Works for every backbone in models.py. A checkpoint saved from a DataParallel
    model (keys starting with "module.") is handled too.
    """
    import torch
    try:
        from . import models as M
    except ImportError:
        import models as M
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    name = cfg.get("model", "efficientnet")
    net = M.build_model(name, pretrained=False)
    state = {k.removeprefix("module."): v for k, v in ck["model"].items()}
    net.load_state_dict(state)
    net.eval().to(device)
    size, mean, std = ck.get("size"), ck.get("mean"), ck.get("std")
    if size is None:
        size, mean, std = M.data_config(name)
    info = dict(model=name, size=int(size), mean=tuple(mean), std=tuple(std),
                epoch=ck.get("epoch", -1) + 1, best=ck.get("best"), ckpt=ckpt_path,
                params_m=round(M.count_params(net), 2))
    return net, info


def list_frames(manifest, n_frames=32):
    """(face_png, video) pairs for every video, up to n_frames evenly spaced faces each."""
    rows = []
    for video, d in zip(manifest["video"], manifest["face_dir"]):
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        if n_frames and len(pngs) > n_frames:
            pngs = [pngs[round(i)] for i in np.linspace(0, len(pngs) - 1, n_frames)]
        rows += [(p, video) for p in pngs]
    return pd.DataFrame(rows, columns=["file", "video"])


def score_frames(net, info, manifest, cache_csv=None, n_frames=32, batch_size=64,
                 workers=4, amp=True, save_every=50):
    """P(fake) for every face of every video in the manifest.

    cache_csv: frame scores already computed (e.g. an earlier version's output). Videos
    in it are not scored again, and new scores are appended to it every `save_every`
    batches, so a crash or time-out loses almost nothing.
    Returns a DataFrame: video, file, p_fake.
    """
    import torch
    from torch.utils.data import DataLoader
    try:
        from .dataset import FaceDataset
    except ImportError:
        from dataset import FaceDataset

    done = pd.DataFrame(columns=["video", "file", "p_fake"])
    if cache_csv and os.path.exists(cache_csv):
        done = pd.read_csv(cache_csv)
        print(f"Cache: {done.video.nunique()} videos already scored in {cache_csv}")
    todo = manifest[~manifest["video"].isin(set(done["video"]))]
    frames = list_frames(todo, n_frames)
    print(f"Scoring {len(frames)} faces from {todo.shape[0]} videos "
          f"({info['model']}, input {info['size']}x{info['size']})")
    if len(frames) == 0:
        return done

    device = next(net.parameters()).device
    model = net
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(net)  # both T4s
    ds = FaceDataset(frames["file"].tolist(), info["size"], info["mean"], info["std"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    use_amp = amp and device.type == "cuda"
    probs = np.full(len(frames), np.nan, np.float32)
    written = 0

    def flush(upto):
        nonlocal written
        if cache_csv and upto > written:
            part = frames.iloc[written:upto].assign(p_fake=probs[written:upto])
            part[["video", "file", "p_fake"]].to_csv(
                cache_csv, mode="a", index=False, header=not os.path.exists(cache_csv))
            written = upto

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    with torch.inference_mode():
        for b, (x, idx) in enumerate(tqdm(loader, desc="faces", unit="batch")):
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x.to(device, non_blocking=True))
            probs[idx.numpy()] = torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()
            if (b + 1) % save_every == 0:
                flush(int(idx.max()) + 1)
    flush(len(frames))
    new = frames.assign(p_fake=probs)[["video", "file", "p_fake"]]
    return pd.concat([done, new], ignore_index=True) if len(done) else new


# ========================================================================================
# 3. Video scores
# ========================================================================================
def video_scores(frame_scores, manifest):
    """Average the frame scores of each video. Returns the manifest + score, n_faces."""
    agg = (frame_scores.groupby("video")["p_fake"]
           .agg(score="mean", n_faces="count", score_std="std").reset_index())
    out = manifest.drop(columns=["face_dir"], errors="ignore").merge(agg, on="video", how="inner")
    missing = len(manifest) - len(out)
    if missing:
        print(f"Note: {missing} videos have no scores yet (not in the frame scores).")
    return out


def ensemble(video_csvs, how="mean"):
    """Voting ensemble: combine per-video score CSVs of several models.

    video_csvs: {model_name: path_to_video_scores.csv}. Only videos scored by every model
    are kept. how = "mean" (average of P(fake)) or "rank" (average of ranks, which
    ignores differences in calibration between models).
    Returns a DataFrame like a single model's video scores, plus one column per model.
    """
    base, cols = None, []
    for name, path in video_csvs.items():
        df = pd.read_csv(path)
        df = df.rename(columns={"score": f"score_{name}"})
        cols.append(f"score_{name}")
        keep = ["video", f"score_{name}"]
        if base is None:
            base = df.drop(columns=["n_faces", "score_std"], errors="ignore")
        else:
            base = base.merge(df[keep], on="video", how="inner")
    if how == "rank":
        base["score"] = base[cols].rank(pct=True).mean(axis=1)
    else:
        base["score"] = base[cols].mean(axis=1)
    return base


# ========================================================================================
# 4. Metrics and tables
# ========================================================================================
def metrics(labels, scores, threshold=0.5, n_boot=1000, seed=0):
    """AUC (with 95% bootstrap interval), AP, accuracy and error rates at `threshold`."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, s = np.asarray(labels).astype(int), np.asarray(scores, dtype=float)
    out = dict(n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()))
    pred = s >= threshold
    out["acc"] = float((pred == y).mean()) if len(y) else np.nan
    out["missed_fakes"] = float((~pred[y == 1]).mean()) if out["n_fake"] else np.nan
    out["false_alarms"] = float(pred[y == 0].mean()) if out["n_real"] else np.nan
    if out["n_real"] == 0 or out["n_fake"] == 0:
        out.update(AUC=np.nan, CI_low=np.nan, CI_high=np.nan, AP=np.nan)
        return out
    out["AUC"] = roc_auc_score(y, s)
    out["AP"] = average_precision_score(y, s)
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], s[i]))
    out["CI_low"], out["CI_high"] = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return out


def _fmt(rows, first_cols):
    df = pd.DataFrame(rows)
    for c in ["AUC", "CI_low", "CI_high", "AP", "acc", "missed_fakes", "false_alarms"]:
        if c in df:
            df[c] = (df[c] * 100).round(2)  # percentages
    order = first_cols + ["n_real", "n_fake", "AUC", "CI_low", "CI_high", "AP", "acc",
                          "missed_fakes", "false_alarms"]
    return df[[c for c in order if c in df] + [c for c in df if c not in order]]


def results_table(videos, threshold=0.5):
    """The main table: one row per test set, in %, with the paper's number next to it.

    FF++: each fake method against the SAME 140 real test videos, then all 4 together
    (the paper's FF++ number uses Deepfakes, Face2Face, FaceSwap and NeuralTextures).
    Other datasets: all their real videos vs all their fake videos.
    """
    rows = []
    ff = videos[videos.dataset == "FF++"]
    for q in sorted(ff["quality"].dropna().unique()):
        fq = ff[ff.quality == q]
        real = fq[fq.label == 0]
        fakes = fq[fq.label == 1]
        for m in sorted(fakes["method"].unique()):
            part = pd.concat([real, fakes[fakes.method == m]])
            rows.append(dict(test_set=f"FF++ {q}: {m}", **metrics(part.label, part.score, threshold)))
        main4 = fakes[fakes.method.isin(["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"])]
        part = pd.concat([real, main4])
        name = "FF++ (all 4 methods)" if q == "c23" else f"FF++ {q} (all 4 methods)"
        rows.append(dict(test_set=name, **metrics(part.label, part.score, threshold)))
    for d in [d for d in videos.dataset.unique() if d != "FF++"]:
        part = videos[videos.dataset == d]
        rows.append(dict(test_set=d, **metrics(part.label, part.score, threshold)))
    table = _fmt(rows, ["test_set"])
    table["paper_AUC"] = table["test_set"].map(PAPER_AUC)
    table["gap_vs_paper"] = (table["AUC"] - table["paper_AUC"]).round(2)
    return table


def breakdown(videos, by, threshold=0.5, min_videos=10):
    """Failure analysis: AUC and error rates for each value of column `by`, per dataset.

    For a group that has only fakes (e.g. method = "Deepfakes"), the fakes are compared
    with all real videos of the same dataset (and quality), so the AUC still makes sense.
    The missed_fakes / false_alarms columns (at `threshold`) show WHERE it fails.
    Groups with fewer than `min_videos` videos are left out (too noisy).
    """
    if by not in videos or videos[by].isna().all():
        return pd.DataFrame()
    rows = []
    for d, dv in videos.groupby("dataset"):
        if dv[by].isna().all():
            continue
        for v, g in dv.groupby(by):
            if len(g) < min_videos:
                continue
            if g.label.nunique() == 1 and g.label.iloc[0] == 1:   # only fakes
                real = dv[dv.label == 0]
                if "quality" in dv and g["quality"].notna().any() and by != "quality":
                    real = real[real.quality.isin(g.quality.unique())]
                part = pd.concat([real, g])
                vs = "all real videos of this dataset"
            else:
                part, vs = g, "real and fake videos of this group"
            m = metrics(part.label, part.score, threshold)
            m["mean_score"] = round(float(g.score.mean()), 3)
            rows.append(dict(dataset=d, **{by: v}, **m, compared_with=vs))
    if not rows:
        return pd.DataFrame()
    return _fmt(rows, ["dataset", by])


def all_breakdowns(videos, threshold=0.5, min_videos=10):
    """breakdown() for every attribute column that has values. Returns {column: table}."""
    out = {}
    for c in ATTRIBUTE_COLUMNS:
        t = breakdown(videos, c, threshold, min_videos)
        if len(t):
            out[c] = t
    return out


def hardest_videos(videos, k=10):
    """The worst mistakes: real videos with the highest scores, fake videos with the lowest."""
    real = videos[videos.label == 0].nlargest(k, "score").assign(mistake="real, looks fake")
    fake = videos[videos.label == 1].nsmallest(k, "score").assign(mistake="fake, looks real")
    return pd.concat([real, fake], ignore_index=True)


# ========================================================================================
# 5. Figures
# ========================================================================================
BLUE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def results_figure(table, info, log_csv=None, out_png="results_summary.png", title=None):
    """One picture for the instructor: AUC per test set (with the paper's number),
    the training / validation loss curves, and what the task is.
    """
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_log = bool(log_csv) and os.path.exists(log_csv)
    fig = plt.figure(figsize=(13, 6.2 if has_log else 5.2), dpi=150, facecolor="white")
    gs = fig.add_gridspec(1, 2 if has_log else 1, width_ratios=[1.35, 1] if has_log else [1],
                          wspace=0.75)
    ax = fig.add_subplot(gs[0])
    t = table.dropna(subset=["AUC"]).iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y, t["AUC"], height=0.55, color=BLUE, zorder=2)
    err = np.vstack([t["AUC"] - t["CI_low"], t["CI_high"] - t["AUC"]])
    ax.errorbar(t["AUC"], y, xerr=np.nan_to_num(err), fmt="none", ecolor=TEXT2, elinewidth=1,
                capsize=2, zorder=3)
    for yi, (_, r) in zip(y, t.iterrows()):
        label = f"{r.AUC:.2f}"
        if not np.isnan(r.paper_AUC):
            ax.plot([r.paper_AUC] * 2, [yi - 0.38, yi + 0.38], color=TEXT, linewidth=2, zorder=4)
            label += f"   (paper {r.paper_AUC:.2f})"
        ax.text(102, yi, label, va="center", fontsize=9, color=TEXT, clip_on=False)
    ax.set_yticks(y, [f"{s}  (n={int(a + b)})" for s, a, b in zip(t.test_set, t.n_real, t.n_fake)],
                  fontsize=9, color=TEXT)
    lo = max(0, min(50, np.floor(t["AUC"].min() / 10) * 10 - 10))
    ax.set_xlim(lo, 100)
    ax.set_xlabel("Video-level AUC (%)  ·  bar = ours (95% interval)  ·  black tick = SBI paper",
                  color=TEXT2, fontsize=9)
    _style(ax)
    ax.set_title("Video-level AUC per test set", loc="left", color=TEXT, fontsize=11, pad=10)

    if has_log:
        log = pd.read_csv(log_csv)
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(log.epoch, log.train_loss, color=BLUE, linewidth=2, label="training loss")
        ax2.plot(log.epoch, log.val_loss, color="#f47230", linewidth=2, label="validation loss")
        best = log.loc[log.val_auc.idxmax()]
        ax2.axvline(best.epoch, color=GRAY, linewidth=1, linestyle="--")
        ax2.text(best.epoch, ax2.get_ylim()[1], f" best val AUC {best.val_auc:.4f}\n epoch {int(best.epoch)}",
                 va="top", fontsize=8, color=TEXT2)
        ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax2.set_xlabel("epoch", color=TEXT2, fontsize=9)
        ax2.set_ylabel("cross-entropy loss (real vs SBI fake)", color=TEXT2, fontsize=9)
        ax2.legend(frameon=False, fontsize=9, labelcolor=TEXT)
        _style(ax2)
        ax2.grid(axis="y", color=GRID, linewidth=0.8)
        ax2.set_title("Training curves", loc="left", color=TEXT, fontsize=11, pad=10)

    title = title or (f"SBI deepfake detector · {info['model']} ({info.get('params_m', '?')} M params, "
                      f"input {info['size']}) · trained on FF++ real faces only")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.005, "Task: binary, real (0) vs fake (1). Score per video = mean P(fake) over up to "
             "32 face frames. FF++ methods are each compared with the same 140 real test videos.\n"
             "Paper numbers: SBI (CVPR 2022) Tables 1-2. The paper tests FF++ on raw videos (ours: c23) "
             "and DFDC on the full test set (ours: the 400-video sample).",
             fontsize=8.5, color=TEXT2)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.17)
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)
    return out_png


def roc_figure(videos, table_sets=None, out_png="roc_curves.png"):
    """ROC curves for the main test sets (one panel each, so lines never overlap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    sets = []
    ff = videos[(videos.dataset == "FF++") & (videos.quality == "c23")]
    if len(ff):
        sets.append(("FF++ c23", ff))
    for d in [d for d in videos.dataset.unique() if d != "FF++"]:
        sets.append((d, videos[videos.dataset == d]))
    sets = [(n, s) for n, s in sets if s.label.nunique() == 2]
    if not sets:
        return None
    fig, axes = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 3.4), dpi=150, squeeze=False)
    for ax, (name, s) in zip(axes[0], sets):
        fpr, tpr, _ = roc_curve(s.label, s.score)
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
        ax.plot(fpr, tpr, color=BLUE, linewidth=2)
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("false positive rate", fontsize=8, color=TEXT2)
        ax.set_ylabel("true positive rate", fontsize=8, color=TEXT2)
        _style(ax)
        ax.grid(color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)
    return out_png


def mistakes_figure(hard, frame_scores, out_png="hardest_videos.png", per_row=8):
    """One face from each of the worst mistakes, with its video score (to look for patterns)."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = frame_scores.groupby("video")["file"].first()
    hard = hard[hard.video.isin(first.index)].reset_index(drop=True)
    if not len(hard):
        return None
    n_rows = int(np.ceil(len(hard) / per_row))
    fig, axes = plt.subplots(n_rows, per_row, figsize=(per_row * 1.6, n_rows * 2.0), dpi=120,
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), hard.iterrows()):
        img = cv2.imread(first[r.video])
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r.mistake.split(',')[0]} · {r.score:.2f}\n{r.dataset} {r.method}",
                     fontsize=6.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)
    return out_png
