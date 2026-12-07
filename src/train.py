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
import ctypes
import gc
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
    optimizer="sgd",          # "sgd" (official SBI) or "adamw" (the usual choice for ViT)
    weight_decay=0.0,         # only used by adamw (0.05 is usual for ViT)
    clip_grad=None,           # e.g. 1.0: clip the gradient norm (stops early loss spikes in ViT)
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
    min_free_gb=3.0,          # stop safely (after saving) if free RAM drops below this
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


def ram_info():
    """(GB used by this process and its workers, GB of RAM still free on the machine)."""
    try:
        import psutil
        me = psutil.Process()
        used = me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True))
        return used / 1e9, psutil.virtual_memory().available / 1e9
    except Exception:
        return float("nan"), float("nan")


def free_memory():
    """Give unused memory back to the system (Python, PyTorch and the C allocator)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Bump this when a bug fix makes older checkpoints unusable.
# 2 = real/fake images interleaved in each batch (fixes the 2-GPU batch-norm shortcut).
CODE_VERSION = 3   # 3 = SBI fakes v2 (29 Nov, official-style blending); 2 = 2-GPU fix (27 Nov)


def find_checkpoint(model):
    """Look for a last.pth from an earlier run of this model among the Kaggle inputs.
    Checkpoints made with older, buggy code are ignored."""
    import glob
    for path in sorted(glob.glob(f"/kaggle/input/**/sbi_{model}/last.pth", recursive=True)):
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if ck.get("code_version", 1) >= CODE_VERSION:
            return path
        print(f"Ignoring {path}: it was made with older code (before the 29 Nov SBI update), so we start fresh.")
    return None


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
        if cfg.get("optimizer", "sgd") == "adamw":
            self.opt = SAM(self.params, torch.optim.AdamW, rho=cfg["rho"], lr=cfg["lr"],
                           weight_decay=cfg.get("weight_decay", 0.0))
        else:
            self.opt = SAM(self.params, torch.optim.SGD, rho=cfg["rho"], lr=cfg["lr"],
                           momentum=cfg["momentum"])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt.base_optimizer,
                                                       linear_decay(cfg["epochs"] or 100))
        self.scaler = LossScaler(self.use_amp)
        self.criterion = nn.CrossEntropyLoss()
        self.start_epoch, self.best = 0, dict(auc=-1.0, loss=float("inf"), epoch=None)
        if cfg["resume"]:
            self._load(cfg["resume"])
        elif not cfg["epochs"]:
            self.set_epochs(100)

        print(f"Model: {cfg['model']} ({M.count_params(net):.2f} M parameters), input {self.size}x{self.size}")
        print(f"Device: {self.device}, GPUs used: {self.n_gpus if self.model is not net else int(self.n_gpus > 0)}, "
              f"mixed precision: {self.use_amp}")
        print(f"Steps per epoch: {len(self.train_loader)} (batch = {cfg['batch_pairs']} real + "
              f"{cfg['batch_pairs']} fake), validation batches: {len(self.val_loader)}")

    def _build_loaders(self, workers):
        """(Re)create the data loaders. Fresh worker processes are started every epoch
        (persistent workers could be left broken after an interrupted cell)."""
        self.cfg["workers"] = workers
        # pin_memory is off: it keeps extra page-locked RAM, and data loading is not the
        # bottleneck here (about 1% of each step).
        common = dict(num_workers=workers, pin_memory=False,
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
        clip = self.cfg.get("clip_grad")
        if ok:
            if clip:
                torch.nn.utils.clip_grad_norm_(self.params, clip)
            self.opt.first_step(zero_grad=True)
            with self._autocast():
                out2 = self.model(x)
            loss2 = self.criterion(out2.float(), y)
            self.scaler.scale(loss2).backward()
            ok = self.scaler.unscale_and_check(self.params)
            if ok:
                if clip:
                    torch.nn.utils.clip_grad_norm_(self.params, clip)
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
        del backup_net, backup_opt
        free_memory()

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
                     code_version=CODE_VERSION,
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
        # Keep the old run's number of epochs unless a new number was given.
        self.set_epochs(self.cfg["epochs"] or ck["cfg"]["epochs"])
        # Carry over the old run's log files, so the loss curves continue.
        old_dir, out = os.path.dirname(os.path.abspath(path)), self.cfg["out_dir"]
        for name in ("log.csv", "steps.csv", "ram.csv"):
            src, dst = os.path.join(old_dir, name), os.path.join(out, name)
            if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
                with open(src) as f:
                    rows = list(csv.reader(f))
                # keep the header and the rows of finished epochs only
                rows = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= self.start_epoch]
                with open(dst, "w", newline="") as f:
                    csv.writer(f).writerows(rows)
        # Keep the old best model too, in case no later epoch beats it.
        src, dst = os.path.join(old_dir, "best.pth"), os.path.join(out, "best.pth")
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
            import shutil
            shutil.copyfile(src, dst)
        print(f"Resumed from {path}: epoch {self.start_epoch} of {self.cfg['epochs']} was finished, "
              f"continuing at epoch {self.start_epoch + 1}. Best val AUC so far: {self.best['auc']:.4f}")

    # ---- the full training run --------------------------------------------------------------
    def _train_epoch(self, epoch, n_epochs, n_steps, steps_path, print_every, t_start):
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
        return sum_loss / n_steps, sum_acc / n_steps, skipped

    def fit(self, print_every=50, max_epochs=None):
        """Train until cfg["epochs"] are done. max_epochs: stop after this many epochs in
        this call (used by run_in_chunks, which restarts the process between chunks).
        Returns the reason it stopped: "finished", "chunk", "time" or "ram"."""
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
        # deadline: set by run_in_chunks for the whole Kaggle run; otherwise max_hours from now
        deadline = cfg.get("deadline") or t_start + cfg["max_hours"] * 3600
        if self.start_epoch > 0 and os.path.exists(log_path):  # epoch time from the earlier run
            try:
                with open(log_path) as f:
                    last = list(csv.DictReader(f))[-1]
                epoch_times.append(float(last["epoch_min"]) * 60)
            except Exception:
                pass
        ram_free = []
        reason, done_here = "finished", 0
        self.model.train()
        for epoch in range(self.start_epoch, n_epochs):
            if max_epochs and done_here >= max_epochs:
                reason = "chunk"
                break
            if epoch_times:  # stop early if the next epoch would not finish in time
                left = deadline - time.time()
                if left < 1.1 * np.mean(epoch_times):
                    print(f"Stopping before epoch {epoch + 1}: not enough time left ({_hms(left)}).")
                    reason = "time"
                    break
            t_ep = time.time()
            lr = self.opt.param_groups[0]["lr"]
            for attempt in range(4):
                try:
                    train_loss, train_acc, skipped = self._train_epoch(
                        epoch, n_epochs, n_steps, steps_path, print_every, t_start)
                    val_loss, val_acc, val_auc = self.validate()
                    break
                except RuntimeError as e:
                    # A data-loading worker died (usually memory). Keep the weights learned
                    # so far, restart the workers (fewer of them) and redo this epoch.
                    if "DataLoader worker" not in str(e) or attempt == 3:
                        raise
                    fewer = max(1, self.cfg["workers"] - 1)
                    print(f"!! Data-loading workers crashed in epoch {epoch + 1} ({e}). "
                          f"Restarting the epoch with {fewer} workers.", flush=True)
                    self._build_loaders(fewer)
                    self.model.train()
            self.sched.step()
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
            free_memory()
            used_gb, free_gb = ram_info()
            ram_path = os.path.join(out, "ram.csv")
            new_file = not os.path.exists(ram_path)
            with open(ram_path, "a", newline="") as f:
                if new_file:
                    csv.writer(f).writerow(["epoch", "ram_used_gb", "ram_free_gb"])
                csv.writer(f).writerow([epoch + 1, round(used_gb, 2), round(free_gb, 2)])
            print(f"== epoch {epoch + 1}/{n_epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} AUC {val_auc:.4f} | {ep_min:.1f} min | "
                  f"RAM used {used_gb:.1f} GB, free {free_gb:.1f} GB"
                  + (" | new best, saved" if better else ""), flush=True)
            done_here += 1
            # Stop safely if the next epoch could run out of RAM (we saw ~2.5 GB lost per epoch).
            ram_free.append(free_gb)
            growth = max([a - b for a, b in zip(ram_free, ram_free[1:])] + [0])
            if free_gb < cfg["min_free_gb"] + 1.5 * growth and epoch + 1 < n_epochs:
                print(f"Stopping safely: only {free_gb:.1f} GB of RAM left. Everything up to epoch "
                      f"{epoch + 1} is saved in last.pth.", flush=True)
                reason = "ram"
                break

        print(f"Stopped ({reason}) after {_hms(time.time() - t_start)}. Best val AUC so far "
              f"{self.best['auc']:.4f} at epoch {self.best['epoch']}. Files in {out}", flush=True)
        return reason


def _epochs_done(out_dir):
    """How many epochs are finished, read from log.csv."""
    try:
        with open(os.path.join(out_dir, "log.csv")) as f:
            return max([int(r["epoch"]) for r in csv.DictReader(f)] + [0])
    except Exception:
        return 0


def run_in_chunks(cfg, chunk_epochs=4, max_failures=3):
    """Train in a series of fresh processes, chunk_epochs epochs each, continuing from
    last.pth every time. A new process starts with clean memory, so a slow memory leak
    (about 2.5 GB per epoch on Kaggle) can never fill up the RAM. If a chunk crashes,
    the next one continues from the last saved epoch."""
    import subprocess
    import sys
    cfg = dict(cfg)
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    cfg.setdefault("deadline", time.time() + cfg["max_hours"] * 3600)
    target, failures = cfg["epochs"], 0
    while True:
        before = _epochs_done(out)
        own = os.path.join(out, "last.pth")
        cfg["resume"] = own if os.path.exists(own) else cfg.get("resume")
        if target is None and cfg["resume"]:  # "auto": keep the old run's number of epochs
            target = torch.load(cfg["resume"], map_location="cpu", weights_only=False,
                                mmap=True)["cfg"]["epochs"]
        if target and before >= target:
            print(f"All {target} epochs are done.")
            return "finished"
        if cfg["deadline"] - time.time() < 20 * 60:
            print("Less than 20 minutes left: stopping here. Continue later with RESUME.")
            return "time"
        cfg_path = os.path.join(out, "chunk_cfg.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        print(f"\n>>> Starting a fresh training process for up to {chunk_epochs} epochs "
              f"(continuing from: {cfg['resume'] or 'nothing, fresh start'})", flush=True)
        here = os.path.dirname(os.path.abspath(__file__))
        proc = subprocess.Popen([sys.executable, "-u", os.path.join(here, "train.py"),
                                 "--cfg", cfg_path, "--chunk", str(chunk_epochs)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, cwd=here)
        for line in proc.stdout:
            print(line, end="", flush=True)
        code = proc.wait()
        after = _epochs_done(out)
        if code != 0:
            print(f"!! The training process stopped with an error (code {code}).", flush=True)
        if after <= before:
            failures += 1
            if failures >= max_failures:
                raise RuntimeError("Training made no progress 3 times in a row; see the errors above.")
        else:
            failures = 0
        free_memory()


def main():
    """Command line:
        python train.py --cfg chunk_cfg.json --chunk 4   (one chunk, used by run_in_chunks)
        python train.py [epochs]                         (a whole run with default settings)"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="?", type=int)
    ap.add_argument("--cfg")
    ap.add_argument("--chunk", type=int)
    args = ap.parse_args()
    if args.cfg:
        with open(args.cfg) as f:
            cfg = json.load(f)
        trainer = Trainer(cfg)
        trainer.fit(max_epochs=args.chunk)
        return
    cfg = dict(DEFAULT_CFG)
    if args.epochs:
        cfg["epochs"] = args.epochs
    trainer = Trainer(cfg)
    trainer.speed_test(20)
    trainer.fit()


if __name__ == "__main__":
    main()
