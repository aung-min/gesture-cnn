# =========================
# src/train.py
# =========================
from __future__ import annotations
import argparse, os, csv
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from tqdm import tqdm
from .dataset import make_loaders, CLASS_NAMES
from .model import build_model
from .utils import set_seed, device, ensure_dir


def train(args):
    set_seed(42)
    d = device()
    ensure_dir('runs')

    train_loader, val_loader, _ = make_loaders(args.data_dir, args.img_size, args.batch)
    model = build_model(args.model, num_classes=len(CLASS_NAMES), pretrained=not args.no_pretrain).to(d)

    # Optionally freeze backbone for TL warmup
    if args.model in ('mobilenet', 'mobilenetv2', 'mnv2') and args.freeze_epochs > 0:
        for p in model.backbone.features.parameters():
            p.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    opt = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=args.epochs)

    acc = MulticlassAccuracy(num_classes=len(CLASS_NAMES)).to(d)
    f1 = MulticlassF1Score(num_classes=len(CLASS_NAMES), average='macro').to(d)

    best_val = 0.0
    ckpt_path = 'runs/best.pt'
    log_path = 'runs/train_log.csv'

    # init CSV log
    with open(log_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'val_acc', 'val_macroF1', 'lr'])

    for epoch in range(1, args.epochs + 1):
        # unfreeze after warmup if TL
        if args.model in ('mobilenet', 'mobilenetv2', 'mnv2') and epoch == args.freeze_epochs + 1:
            for p in model.backbone.features.parameters():
                p.requires_grad = True
            opt = Adam(model.parameters(), lr=args.lr * args.unfreeze_lr_mult, weight_decay=1e-4)

        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        running_loss = 0.0
        for x, y in pbar:
            x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            running_loss += loss.item() * x.size(0)
        sched.step()

        # Validation
        model.eval()
        acc.reset(); f1.reset()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(d), y.to(d)
                logits = model(x)
                acc.update(logits, y)
                f1.update(logits, y)
        val_acc = acc.compute().item()
        val_f1 = f1.compute().item()
        avg_loss = running_loss / len(train_loader.dataset)
        cur_lr = float(opt.param_groups[0]['lr'])
        print(f"epoch={epoch} loss={avg_loss:.4f} val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} lr={cur_lr:.6f}")

        # log
        with open(log_path, 'a', newline='') as f:
            w = csv.writer(f)
            w.writerow([epoch, avg_loss, val_acc, val_f1, cur_lr])

        # checkpoint
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model': model.state_dict(), 'img_size': args.img_size, 'classes': CLASS_NAMES, 'model_name': args.model}, ckpt_path)
            print(f"Saved: {ckpt_path} (val_acc={val_acc:.4f})")

    print("Training done. Best val_acc=", best_val)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str, required=True)
    ap.add_argument('--img_size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--model', type=str, default='cnn', choices=['cnn', 'mobilenetv2', 'mobilenet', 'mnv2'])
    ap.add_argument('--freeze_epochs', type=int, default=3, help='For TL: epochs to keep backbone frozen')
    ap.add_argument('--unfreeze_lr_mult', type=float, default=0.5, help='LR multiplier after unfreezing')
    ap.add_argument('--no_pretrain', action='store_true', help='Disable ImageNet weights for MobileNetV2')
    args = ap.parse_args()
    train(args)