# =========================
# src/eval.py
# =========================
from __future__ import annotations
import argparse, os
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from .dataset import make_loaders, CLASS_NAMES
from .model import SmallGestureCNN
from .utils import device, ensure_dir


def evaluate(args):
    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model = SmallGestureCNN(num_classes=len(CLASS_NAMES)).to(d)
    model.load_state_dict(ckpt['model'])
    model.eval()

    _, _, test_loader = make_loaders(args.data_dir, args.img_size, batch=64)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(d)
            logits = model(x)
            preds = logits.argmax(1).cpu().numpy()
            y_pred.extend(list(preds))
            y_true.extend(list(y.numpy()))

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3)
    print(report)

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    ensure_dir(args.out)
    plt.figure(figsize=(6,5))
    plt.imshow(cm_norm, interpolation='nearest')
    plt.title('Normalized Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45)
    plt.yticks(tick_marks, CLASS_NAMES)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(args.out, 'confusion_matrix.png'), dpi=200, bbox_inches='tight')

    # Save label file for webcam demo
    with open(os.path.join(args.out, 'labels.txt'), 'w') as f:
        f.write('\n'.join(CLASS_NAMES))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--data_dir', type=str, required=True)
    ap.add_argument('--img_size', type=int, default=128)
    ap.add_argument('--out', type=str, default='report')
    args = ap.parse_args()
    evaluate(args)
