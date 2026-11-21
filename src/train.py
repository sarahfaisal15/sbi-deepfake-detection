"""Training loop (TO DO). Run on Kaggle with a GPU, as a committed version.

Plan (see HANDOVER.md section 10.1, and check the official SBI code for exact values):
  - model = models.build_model(name)
  - optimiser: SAM with an SGD base, learning rate about 0.001
  - loss: cross-entropy; mixed precision (torch.autocast) to save GPU memory and time
  - FIRST do a speed test (about 20 steps) to measure seconds per step, then pick the
    number of epochs so the run fits in Kaggle's 12-hour limit
  - every epoch: save a checkpoint to /kaggle/working and append
    epoch, train_loss, val_loss, val_auc to a CSV (needed for the loss-curve comparison)
"""


def main():
    raise NotImplementedError("Training loop not written yet.")


if __name__ == "__main__":
    main()
