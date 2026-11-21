"""Evaluation: frame scores -> video scores -> AUC (TO DO).

Plan (see HANDOVER.md section 10.2):
  - For each test video folder, crop and resize every face the same way as in training
    (no blending), and get P(fake) for each frame.
  - Average the frames of a video to get one video score.
  - Report video-level AUC for: each FF++ fake method vs. the 140 real test videos,
    FF++ overall, and Celeb-DF v2 (518 videos). Accuracy at 0.5 and AP are optional.
  - Save a per-video scores CSV for every model in results/.
  - Compare with the paper: 93.18% AUC on Celeb-DF v2 with EfficientNet-B4.

Celeb-DF labels: in List_of_testing_videos.txt, 1 = real and 0 = fake, so use
label = 1 - value (then 1 = fake, like the rest of the project).
"""


def video_scores(frame_scores_by_video):
    """Average frame scores per video. Input: {video: [p_fake, ...]}."""
    return {v: sum(s) / len(s) for v, s in frame_scores_by_video.items() if s}


def video_auc(labels, scores):
    """Video-level ROC AUC (labels: 1 = fake)."""
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(labels, scores)
