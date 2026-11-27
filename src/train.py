"""SBI training loop. Run on Kaggle with a GPU, as a committed version.

Settings taken from the official SBI code (github.com/mapooon/SelfBlendedImages,
src/train_sbi.py, src/model.py, src/configs/sbi/base.json, src/utils/scheduler.py):

  setting                 official                         here
  backbone                EfficientNet-B4, AdvProp weights  tf_efficientnet_b4.ap_in1k (timm)
  input size              380                              380 (from the timm config)
  batch                   32 = 16 real + 16 SBI fakes      same (batch_pairs = 16)
  frames per video        8 (evenly spaced)                same (n_frames = 8)
  optimiser               SAM, SGD base, lr 0.001,         same
                          momentum 0.9, rho 0.05,
                          no weight decay
  loss                    cross-entropy, 2 classes         same
  epochs                  100                              chosen from the speed test
  learning-rate schedule  constant, then linear decay to 0  same shape, scaled to our epochs
                          over the last 25% of epochs
  checkpoints             best 5 by validation AUC         best.pth (best val AUC) + last.pth
  mixed precision         no                               yes (fp16), to fit Kaggle's time
  validation              val split, 8 frames, fixed seed  same

Usage (in the Kaggle notebook):
    from train import Trainer
    trainer = Trainer(CFG)       # loads data, model and optimiser
    trainer.speed_test(20)       # seconds per step -> how many epochs fit
    trainer.fit()                # trains, saves log.csv / steps.csv / best.pth / last.pth
"""
import copy
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

try:
    from . import dataset as D
    from . import models as M
except ImportError:
    import dataset as D
    import models as M


DEFAULT_CFG = dict(
    model="efficientnet",     # efficientnet | xception | resnet50 | vit | mesonet
    epochs=20,                # set this from the speed test
    batch_pairs=16,           # 16 real + 16 fake = 32 images per step
    lr=0.001,
    momentum=0.9,
    rho=0.05,                 # SAM neighbourhood size
    n_frames=8,               # faces per video per epoch (we saved up to 32)
    workers=4,                # Kaggle has 4 CPU cores
    amp=True,                 # mixed precision (fp16) on the GPU
    multi_gpu=True,           # use both GPUs on "GPU T4 x2"
    max_hours=11.0,           # stop before Kaggle's 12-hour limit
    seed=5,                   # the official code uses seed 5
    out_dir="/kaggle/working/sbi_efficientnet",
    face_root=None,           # None = find faces/original in /kaggle/input
    split_dir=None,           # None = find splits/ in /kaggle/input
    resume=None,              # path to a last.pth to continue from
    max_videos=None,          # e.g. 20 for a quick test; None = all 720 / 140
)


# ----------------------------------------------------------------------------------------
# SAM optimiser (same as the official utils/sam.py, from github.com/davda54/sam)
# ----------------------------------------------------------------------------------------
class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimisation. Each step needs two forward/backward passes:
    first_step() moves the weights to the worst point nearby, second_step() goes back
    and does the real SGD update with the gradient from that point."""

    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def undo_first_step(self):
        """Go back to the original weights without updating (used if fp16 overflowed)."""
        for group in self.param_groups:
            for p in group["params"]:
                if "e_w" in self.state[p]:
                    p.sub_(self.state[p].pop("e_w"))

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if "e_w" in self.state[p]:
                    p.sub_(self.state[p].pop("e_w"))
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure=None):
        raise NotImplementedError("Use first_step() and second_step().")

    def _grad_norm(self):
        dev = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([p.grad.norm(p=2).to(dev)
                                       for g in self.param_groups for p in g["params"]
                                       if p.grad is not None]), p=2)

    # The SGD momentum lives in the base optimiser, so save and load that one.
    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups


class LossScaler:
    """Simple dynamic loss scaling for fp16. (torch's GradScaler expects one optimizer
    step per update, but SAM needs two, so we do the scaling by hand.)"""

    def __init__(self, enabled, init_scale=2.0 ** 16, growth_interval=2000):
        self.enabled, self.scale_value = enabled, init_scale
        self.growth_interval, self.good_steps = growth_interval, 0

    def scale(self, loss):
        return loss * self.scale_value if self.enabled else loss

    def unscale_and_check(self, params):
        """Divide the gradients by the scale; return False if any is inf / nan."""
        grads = [p.grad for p in params if p.grad is not None]
        if not self.enabled:
            return True
        torch._foreach_mul_(grads, 1.0 / self.scale_value)
        return bool(torch.isfinite(torch.stack(torch._foreach_norm(grads))).all())

    def update(self, ok):
        if not self.enabled:
            return
        if ok:
            self.good_steps += 1
            if self.good_steps >= self.growth_interval:
                self.scale_value *= 2
                self.good_steps = 0
        else:
            self.scale_value /= 2
            self.good_steps = 0

    def state_dict(self):
        return dict(scale_value=self.scale_value, good_steps=self.good_steps)

    def load_state_dict(self, d):
        self.scale_value, self.good_steps = d["scale_value"], d["good_steps"]


def linear_decay(n_epochs):
    """Official LinearDecayLR: constant lr, then linear decay over the last quarter."""
    start = int(n_epochs / 4 * 3)
    return lambda e: 1.0 if e <= start else max(0.0, 1 - (e - start) / max(1, n_epochs - start))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


# ----------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg=None, **overrides):
        cfg = {**DEFAULT_CFG, **(cfg or {}), **overrides}
        self.cfg = cfg
        set_seed(cfg["seed"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = cfg["amp"] and self.device.type == "cuda"
        torch.backends.cudnn.benchmark = True
        os.makedirs(cfg["out_dir"], exist_ok=True)

        # ---- data -------------------------------------------------------------------
        face_root = cfg["face_root"] or D.find_input("faces/original")
        split_dir = cfg["split_dir"] or os.path.dirname(D.find_input("splits/train.json"))
        self.size, self.mean, self.std = M.data_config(cfg["model"])
        ids = {s: D.load_split_ids(os.path.join(split_dir, f"{s}.json")) for s in ("train", "val")}
        if cfg["max_videos"]:
            ids = {s: v[:cfg["max_videos"]] for s, v in ids.items()}
        files = {}
        for s in ("train", "val"):
            files[s], missing = D.list_face_files(face_root, ids[s], cfg["n_frames"])
            print(f"{s}: {len(ids[s])} videos, {len(files[s])} faces"
                  + (f", {len(missing)} videos with no faces: {missing[:5]}" if missing else ""))
        self.train_set = D.SBIDataset(files["train"], self.size, self.mean, self.std, train=True)
        self.val_set = D.SBIDataset(files["val"], self.size, self.mean, self.std, train=False,
                                    seed=cfg["seed"])
        self._build_loaders(cfg["workers"])

        # ---- model and optimiser ----------------------------------------------------
        net = M.build_model(cfg["model"], pretrained=True).to(self.device)
        self.net = net  # the plain model (saved in checkpoints)
        self.n_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.model = nn.DataParallel(net) if (cfg["multi_gpu"] and self.n_gpus > 1) else net
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.opt = SAM(self.params, torch.optim.SGD, rho=cfg["rho"], lr=cfg["lr"],
                       momentum=cfg["momentum"])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt.base_optimizer,
                                                       linear_decay(cfg["epochs"]))
        self.scaler = LossScaler(self.use_amp)
        self.criterion = nn.CrossEntropyLoss()
        self.start_epoch, self.best = 0, dict(auc=-1.0, loss=float("inf"), epoch=None)
        if cfg["resume"]:
            self._load(cfg["resume"])

        print(f"Model: {cfg['model']} ({M.count_params(net):.2f} M parameters), input {self.size}x{self.size}")
        print(f"Device: {self.device}, GPUs used: {self.n_gpus if self.model is not net else int(self.n_gpus > 0)}, "
              f"mixed precision: {self.use_amp}")
        print(f"Steps per epoch: {len(self.train_loader)} (batch = {cfg['batch_pairs']} real + "
              f"{cfg['batch_pairs']} fake), validation batches: {len(self.val_loader)}")

    def _build_loaders(self, workers):
        """(Re)create the data loaders. Fresh worker processes are started every epoch
        (persistent workers could be left broken after an interrupted cell)."""
        self.cfg["workers"] = workers
        common = dict(num_workers=workers, pin_memory=self.device.type == "cuda",
                      prefetch_factor=2 if workers > 0 else None)
        self.train_loader = DataLoader(self.train_set, batch_size=self.cfg["batch_pairs"],
                                       shuffle=True, drop_last=True, **common)
        self.val_loader = DataLoader(self.val_set, batch_size=self.cfg["batch_pairs"],
                                     shuffle=False, **common)

    def set_epochs(self, n_epochs):
        """Change the number of epochs (rebuilds the learning-rate schedule)."""
        self.cfg["epochs"] = int(n_epochs)
        done = self.sched.last_epoch  # epochs already finished (0 for a new run)
        self.sched.lr_lambdas = [linear_decay(self.cfg["epochs"])]
        for g, base in zip(self.opt.param_groups, self.sched.base_lrs):
            g["lr"] = base * self.sched.lr_lambdas[0](done)

    # ---- one training step (SAM: two forward/backward passes) ----------------------------
    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)

    def train_step(self, x, y):
        with self._autocast():
            out = self.model(x)
        loss = self.criterion(out.float(), y)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        ok = self.scaler.unscale_and_check(self.params)
        if ok:
            self.opt.first_step(zero_grad=True)
            with self._autocast():
                out2 = self.model(x)
            loss2 = self.criterion(out2.float(), y)
            self.scaler.scale(loss2).backward()
            ok = self.scaler.unscale_and_check(self.params)
            if ok:
                self.opt.second_step(zero_grad=True)
            else:
                self.opt.undo_first_step()
        self.opt.zero_grad(set_to_none=True)
        self.scaler.update(ok)
        return out.detach(), loss.detach(), ok

    # ---- validation ---------------------------------------------------------------------
    @torch.no_grad()
    def validate(self, max_batches=None):
        self.model.eval()
        losses, probs, labels = [], [], []
        for b, batch in enumerate(self.val_loader):
            if max_batches and b >= max_batches:
                break
            x, y = D.pair_batch(batch, self.device)
            with self._autocast():
                out = self.model(x)
            losses.append(self.criterion(out.float(), y).item())
            probs += out.float().softmax(1)[:, 1].cpu().tolist()
            labels += y.cpu().tolist()
        self.model.train()
        probs, labels = np.array(probs), np.array(labels)
        acc = float(((probs > 0.5) == labels).mean())
        return float(np.mean(losses)), acc, float(roc_auc_score(labels, probs))

    # ---- speed test -----------------------------------------------------------------------
    def speed_test(self, n_steps=20, n_val=5, warmup=3):
        """Run the speed test. If the data-loading workers crash, try again with fewer."""
        backup = (copy.deepcopy({k: v.cpu() for k, v in self.net.state_dict().items()}),
                  copy.deepcopy(self.opt.state_dict()), self.scaler.state_dict())
        while True:
            try:
                return self._speed_test(n_steps, n_val, warmup)
            except RuntimeError as e:
                self.net.load_state_dict(backup[0])  # undo any steps already taken
                self.opt.load_state_dict(backup[1])
                self.scaler.load_state_dict(backup[2])
                if "DataLoader worker" not in str(e) or self.cfg["workers"] == 0:
                    raise
                fewer = self.cfg["workers"] // 2
                print(f"\nData-loading workers crashed ({e}).\nTrying again with {fewer} workers...\n")
                self._build_loaders(fewer)

    def _speed_test(self, n_steps=20, n_val=5, warmup=3):
        """Time n_steps training steps (after a few warm-up steps) and n_val validation
        batches, then estimate the time per epoch and how many epochs fit in max_hours.
        The model and optimiser are put back afterwards, so this does not change training."""
        backup_net = copy.deepcopy({k: v.cpu() for k, v in self.net.state_dict().items()})
        backup_opt = copy.deepcopy(self.opt.state_dict())
        backup_scaler = self.scaler.state_dict()
        self.model.train()
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        it = iter(self.train_loader)
        t_data = t_total = 0.0
        losses = []
        print(f"Speed test: {warmup} warm-up steps + {n_steps} timed steps...")
        for step in range(warmup + n_steps):
            t0 = time.time()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(self.train_loader)
                batch = next(it)
            x, y = D.pair_batch(batch, self.device)
            sync()
            t1 = time.time()
            _, loss, _ = self.train_step(x, y)
            losses.append(loss.item())
            sync()
            t2 = time.time()
            if step >= warmup:
                t_data += t1 - t0
                t_total += t2 - t0
            print(f"  step {step + 1:2d}  loss {losses[-1]:.4f}  {t2 - t0:.2f} s"
                  + ("  (warm-up)" if step < warmup else ""))
        del it

        n_val = max(1, min(n_val, len(self.val_loader)))
        t0 = time.time()
        self.validate(max_batches=n_val)
        sync()
        val_per_batch = (time.time() - t0) / n_val

        self.net.load_state_dict(backup_net)
        self.opt.load_state_dict(backup_opt)
        self.scaler.load_state_dict(backup_scaler)

        sec_step = t_total / n_steps
        epoch_s = sec_step * len(self.train_loader) + val_per_batch * len(self.val_loader)
        budget_s = self.cfg["max_hours"] * 3600 - 15 * 60   # keep 15 min for setup / saving
        fit = max(1, int(budget_s // epoch_s))
        mem = torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0
        print("\n=========== SPEED TEST RESULT ===========")
        print(f"Seconds per training step : {sec_step:.2f}  "
              f"(waiting for data: {100 * t_data / max(t_total, 1e-9):.0f}% of it)")
        print(f"Training time per epoch   : {sec_step * len(self.train_loader) / 60:.1f} min "
              f"({len(self.train_loader)} steps)")
        print(f"Validation per epoch      : {val_per_batch * len(self.val_loader) / 60:.1f} min")
        print(f"TOTAL per epoch           : {epoch_s / 60:.1f} min")
        print(f"GPU memory used (peak)    : {mem:.1f} GB")
        print(f"Epochs that fit in {self.cfg['max_hours']} h  : {fit}")
        print(f"Official SBI uses 100 epochs = {_hms(100 * epoch_s)} on this machine")
        print("=========================================")
        if t_data > 0.5 * t_total:
            print("NOTE: more than half the time is spent waiting for data (CPU is the bottleneck).")
        return dict(sec_per_step=sec_step, epoch_min=epoch_s / 60, epochs_that_fit=fit,
                    data_wait_frac=t_data / max(t_total, 1e-9), peak_mem_gb=mem)

    # ---- saving and loading ---------------------------------------------------------------
    def _save(self, path, epoch, full):
        state = dict(model=self.net.state_dict(), epoch=epoch, cfg=self.cfg, best=self.best,
                     size=self.size, mean=self.mean, std=self.std)
        if full:
            state.update(optimizer=self.opt.state_dict(), sched=self.sched.state_dict(),
                         scaler=self.scaler.state_dict())
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)  # never leave a half-written file

    def _load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(ck["model"])
        if "optimizer" in ck:
            self.opt.load_state_dict(ck["optimizer"])
            self.sched.load_state_dict(ck["sched"])
            self.scaler.load_state_dict(ck["scaler"])
        self.start_epoch, self.best = ck["epoch"] + 1, ck["best"]
        # Recompute the learning rate in case the number of epochs changed.
        for g, base in zip(self.opt.param_groups, self.sched.base_lrs):
            g["lr"] = base * self.sched.lr_lambdas[0](self.sched.last_epoch)
        print(f"Resumed from {path}: continuing at epoch {self.start_epoch + 1}")

    # ---- the full training run --------------------------------------------------------------
    def fit(self, print_every=50):
        cfg, out = self.cfg, self.cfg["out_dir"]
        n_epochs, n_steps = cfg["epochs"], len(self.train_loader)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump({**cfg, "input_size": self.size, "mean": self.mean, "std": self.std}, f, indent=2)
        log_path, steps_path = os.path.join(out, "log.csv"), os.path.join(out, "steps.csv")
        if self.start_epoch == 0:
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss",
                                        "val_acc", "val_auc", "epoch_min", "skipped_steps"])
            with open(steps_path, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "step", "global_step", "train_loss", "train_acc"])

        t_start, epoch_times = time.time(), []
        self.model.train()
        for epoch in range(self.start_epoch, n_epochs):
            if epoch_times:  # stop early if the next epoch would not finish in time
                left = cfg["max_hours"] * 3600 - (time.time() - t_start)
                if left < 1.1 * np.mean(epoch_times):
                    print(f"Stopping before epoch {epoch + 1}: not enough time left ({_hms(left)}).")
                    break
            t_ep = time.time()
            lr = self.opt.param_groups[0]["lr"]
            sum_loss = sum_acc = 0.0
            skipped = 0
            for step, batch in enumerate(self.train_loader):
                x, y = D.pair_batch(batch, self.device)
                logits, loss, ok = self.train_step(x, y)
                skipped += not ok
                loss_v = loss.item()
                acc_v = (logits.argmax(1) == y).float().mean().item()
                sum_loss += loss_v
                sum_acc += acc_v
                if step % 20 == 0:
                    with open(steps_path, "a", newline="") as f:
                        csv.writer(f).writerow([epoch + 1, step, epoch * n_steps + step,
                                                round(loss_v, 5), round(acc_v, 4)])
                if step % print_every == 0:
                    print(f"epoch {epoch + 1}/{n_epochs} step {step}/{n_steps} "
                          f"loss {loss_v:.4f} ({_hms(time.time() - t_start)} so far)", flush=True)
            self.sched.step()
            train_loss, train_acc = sum_loss / n_steps, sum_acc / n_steps

            val_loss, val_acc, val_auc = self.validate()
            ep_min = (time.time() - t_ep) / 60
            epoch_times.append(ep_min * 60)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch + 1, lr, round(train_loss, 5), round(train_acc, 4),
                                        round(val_loss, 5), round(val_acc, 4), round(val_auc, 5),
                                        round(ep_min, 2), skipped])
            better = (val_auc > self.best["auc"]
                      or (val_auc == self.best["auc"] and val_loss < self.best["loss"]))
            if better:
                self.best = dict(auc=val_auc, loss=val_loss, epoch=epoch + 1)
                self._save(os.path.join(out, "best.pth"), epoch, full=False)
            self._save(os.path.join(out, "last.pth"), epoch, full=True)
            print(f"== epoch {epoch + 1}/{n_epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} AUC {val_auc:.4f} | {ep_min:.1f} min"
                  + (" | new best, saved" if better else ""), flush=True)

        print(f"Done in {_hms(time.time() - t_start)}. Best val AUC {self.best['auc']:.4f} "
              f"at epoch {self.best['epoch']}. Files in {out}")
        return self.best


def main():
    """Command-line use: python train.py [epochs]"""
    import sys
    cfg = dict(DEFAULT_CFG)
    if len(sys.argv) > 1:
        cfg["epochs"] = int(sys.argv[1])
    trainer = Trainer(cfg)
    trainer.speed_test(20)
    trainer.fit()


if __name__ == "__main__":
    main()
