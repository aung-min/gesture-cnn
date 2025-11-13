# src/ablation.py
from __future__ import annotations
import argparse
import csv
import os
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from tqdm import tqdm

from .dataset import make_loaders
from .model import build_model
from .utils import set_seed, device, ensure_dir
from torch import amp  # new AMP API


def tic() -> float:
    return time.perf_counter()


def toc(t0: float) -> float:
    return time.perf_counter() - t0


def run_once(data_dir: str, model_name: str, img_size: int, epochs: int, batch: int, lr: float):
    set_seed(42)
    d = device()

    # ---- dataset ----
    train_loader, val_loader, test_loader = make_loaders(data_dir, img_size, batch)
    n_classes = len(getattr(train_loader.dataset, "classes", [])) or 1

    # ---- model / opt / sched ----
    model = build_model(model_name, num_classes=n_classes).to(d)
    criterion = nn.CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs)

    acc_val = MulticlassAccuracy(num_classes=n_classes).to(d)
    f1_val  = MulticlassF1Score(num_classes=n_classes, average='macro').to(d)
    acc_test = MulticlassAccuracy(num_classes=n_classes).to(d)
    f1_test  = MulticlassF1Score(num_classes=n_classes, average='macro').to(d)

    # --- NEW: per-epoch log file (header once) ---
    import csv as _csv
    log_dir = os.path.join("runs", "logs")
    ensure_dir(log_dir)
    log_path = os.path.join(log_dir, f"{model_name}_{img_size}.csv")
    with open(log_path, "w", newline="") as _f:
        _w = _csv.writer(_f)
        _w.writerow(["epoch","train_loss","val_acc","val_f1"])

    # ---- checkpointing / early stop ----
    best_f1 = -1.0
    patience, bad = 3, 0
    ckpt_dir = os.path.join("runs", "models")
    ensure_dir(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, f"{model_name}_{img_size}.pt")

    t_train = tic()
    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"{model_name}@{img_size} epoch {epoch}/{epochs}"):
            x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            running += loss.item()
        sched.step()
        train_loss = running / max(1, len(train_loader))
        print(f"[train] epoch {epoch} loss={train_loss:.4f}")

        # ---- validate ----
        model.eval()
        acc_val.reset(); f1_val.reset()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
                logits = model(x)
                acc_val.update(logits, y)
                f1_val.update(logits, y)
        val_acc = acc_val.compute().item()
        val_f1  = f1_val.compute().item()
        print(f"[val] epoch {epoch} acc={val_acc:.4f} f1={val_f1:.4f}")

        # --- NEW: append one row per epoch (INSIDE loop, after val) ---
        with open(log_path, "a", newline="") as _f:
            _w = _csv.writer(_f)
            _w.writerow([epoch, f"{train_loss:.6f}", f"{val_acc:.6f}", f"{val_f1:.6f}"])
        print(f"[log] {log_path}")

        # ---- save best / early stop ----
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_name": model_name,
                "img_size":   img_size,
                "state_dict": model.state_dict(),
                "class_names": getattr(train_loader.dataset, "classes", []),
                "val_acc": val_acc, "val_f1": val_f1, "epoch": epoch,
            }, ckpt_path)
            print(f"[save↑] {ckpt_path} (val_f1={val_f1:.4f})")
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[early-stop] no val F1 improvement for {patience} epochs.")
                break

    train_time = toc(t_train)

    # ---- test with best checkpoint ----
    ckpt = torch.load(ckpt_path, map_location=d)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    acc_test.reset(); f1_test.reset()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            logits = model(x)
            acc_test.update(logits, y)
            f1_test.update(logits, y)
    test_acc = acc_test.compute().item()
    test_f1  = f1_test.compute().item()
    print(f"[test] acc={test_acc:.4f} f1={test_f1:.4f}  (best val_f1={best_f1:.4f})")
    return test_acc, test_f1, train_time
    """Train one model configuration, save best checkpoint by val F1, return (test_acc, test_f1, train_time_sec)."""
    set_seed(42)
    d = device()

    # ---- dataset ----
    train_loader, val_loader, test_loader = make_loaders(data_dir, img_size, batch)
    n_classes = len(getattr(train_loader.dataset, "classes", [])) or 1

    # ---- model ----
    model = build_model(model_name, num_classes=n_classes).to(d)

    # torch.compile disabled (avoids Triton requirement)
    print("[compile] skipped (disabled)")

    # ---- optimizer / scheduler / metrics ----
    criterion = nn.CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs)

    acc_val = MulticlassAccuracy(num_classes=n_classes).to(d)
    f1_val  = MulticlassF1Score(num_classes=n_classes, average='macro').to(d)
    acc_test = MulticlassAccuracy(num_classes=n_classes).to(d)
    f1_test  = MulticlassF1Score(num_classes=n_classes, average='macro').to(d)

    # New AMP API
    scaler = amp.GradScaler('cuda') if torch.cuda.is_available() else amp.GradScaler()

    # ---- training control ----
    best_f1 = -1.0
    patience, bad = 3, 0
    ckpt_dir = os.path.join("runs", "models")
    ensure_dir(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, f"{model_name}_{img_size}.pt")

    # --- inside run_once(...) before training loop ---
    import csv as _csv
    log_dir = os.path.join("runs", "logs")
    ensure_dir(log_dir)
    log_path = os.path.join(log_dir, f"{model_name}_{img_size}.csv")
    with open(log_path, "w", newline="") as _f:
        _w = _csv.writer(_f)
        _w.writerow(["epoch","train_loss","val_acc","val_f1"])

    # --- inside training loop, after computing running loss and val metrics ---
    with open(log_path, "a", newline="") as _f:
        _w = _csv.writer(_f)
        _w.writerow([epoch, f"{running/len(train_loader):.6f}", f"{val_acc:.6f}", f"{val_f1:.6f}"])
    print(f"[log] {log_path}")


    # ---- training loop ----
    t_train = tic()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0

        for x, y in tqdm(train_loader, desc=f"{model_name}@{img_size} epoch {epoch}/{epochs}"):
            x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()

        sched.step()
        print(f"[train] epoch {epoch} loss={running/len(train_loader):.4f}")

        # ---- validation ----
        model.eval()
        acc_val.reset(); f1_val.reset()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
                with amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                    logits = model(x)
                acc_val.update(logits, y)
                f1_val.update(logits, y)
        val_acc = acc_val.compute().item()
        val_f1  = f1_val.compute().item()
        print(f"[val] epoch {epoch} acc={val_acc:.4f} f1={val_f1:.4f}")

        # ---- save only if improved ----
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_name": model_name,
                "img_size":   img_size,
                "state_dict": model.state_dict(),
                "class_names": getattr(train_loader.dataset, "classes", []),
                "val_acc": val_acc, "val_f1": val_f1, "epoch": epoch,
            }, ckpt_path)
            print(f"[save↑] {ckpt_path} (val_f1={val_f1:.4f})")
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[early-stop] no val F1 improvement for {patience} epochs.")
                break

    train_time = toc(t_train)

    # ---- final test using best checkpoint ----
    ckpt = torch.load(ckpt_path, map_location=d)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    acc_test.reset(); f1_test.reset()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            with amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                logits = model(x)
            acc_test.update(logits, y)
            f1_test.update(logits, y)

    test_acc = acc_test.compute().item()
    test_f1  = f1_test.compute().item()

    print(f"[test] acc={test_acc:.4f} f1={test_f1:.4f}  (best val_f1={best_f1:.4f})")
    return test_acc, test_f1, train_time


def main(args):
    ensure_dir(os.path.dirname(args.out) or '.')
    # Tune batch for your GPU VRAM if needed (reduce if OOM).
    configs = [
        ('cnn',         96,  10, 128, 3e-4),
        ('cnn',        128,  15, 128, 3e-4),
        ('mobilenetv2',160,  12, 128, 2e-4),
    ]
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','img_size','epochs','batch','lr','test_acc','test_macroF1','train_time_sec'])
        for (m, sz, ep, bs, lr) in configs:
            print(f"\n=== Running {m}@{sz} ===")
            acc, macro_f1, tt = run_once(args.data_dir, m, sz, ep, bs, lr)
            w.writerow([m, sz, ep, bs, lr, f"{acc:.4f}", f"{macro_f1:.4f}", f"{tt:.1f}"])
            print(f"{m}@{sz}: acc={acc:.4f} f1={macro_f1:.4f} train_time={tt:.1f}s")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='Path with train/val/test subfolders')
    ap.add_argument('--out', default='runs/ablation.csv', help='CSV output path')
    args = ap.parse_args()
    main(args)