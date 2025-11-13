# src/eval_test.py
import argparse, os, torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassConfusionMatrix
import matplotlib.pyplot as plt
import numpy as np
from .model import build_model
from .utils import device, ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--outdir", default="runs/figs",
                    help="Directory to write confusion matrix and per-class F1 CSV")
    ap.add_argument("--tag", default=None,
                    help="Tag used in output filenames; defaults to ckpt filename stem")
    args = ap.parse_args()

    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model_name = ckpt["model_name"]; img_size = ckpt["img_size"]
    class_names = ckpt.get("class_names", None)

    if args.tag is None:
        args.tag = Path(args.ckpt).stem  # e.g., mobilenetv2_160

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    test_ds = datasets.ImageFolder(os.path.join(args.data_dir, "test"), transform=tf)
    if class_names is None: class_names = test_ds.classes
    n_classes = len(test_ds.classes)

    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(model_name, num_classes=n_classes).to(d)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    acc = MulticlassAccuracy(num_classes=n_classes).to(d)
    f1m = MulticlassF1Score(num_classes=n_classes, average="macro").to(d)
    f1p = MulticlassF1Score(num_classes=n_classes, average=None).to(d)
    cm  = MulticlassConfusionMatrix(num_classes=n_classes).to(d)

    with torch.no_grad():
        for x,y in test_loader:
            x,y = x.to(d), y.to(d)
            logits = model(x)
            acc.update(logits,y); f1m.update(logits,y); f1p.update(logits,y); cm.update(logits,y)

    accv = acc.compute().item(); f1mv = f1m.compute().item()
    f1_per = f1p.compute().cpu().numpy()
    mat = cm.compute().cpu().numpy()

    print(f"Test Acc: {accv:.4f} | Macro F1: {f1mv:.4f}")
    for i,cn in enumerate(class_names):
        print(f"{cn:>15}: F1={f1_per[i]:.4f}")

    out_dir = Path(args.outdir); ensure_dir(out_dir)
    csv_path = out_dir / f"per_class_f1_{args.tag}.csv"
    cm_path  = out_dir / f"confusion_matrix_{args.tag}.png"

    # Per-class F1 CSV
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("class,f1\n")
        for cn, v in zip(class_names, f1_per):
            f.write(f"{cn},{v:.6f}\n")

    # Confusion Matrix PNG
    plt.figure(figsize=(8,6))
    plt.imshow(mat, interpolation="nearest")
    plt.title(f"Confusion Matrix ({args.tag})"); plt.colorbar()
    ticks = np.arange(n_classes)
    plt.xticks(ticks, class_names, rotation=45, ha="right"); plt.yticks(ticks, class_names)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)

    print(f"[save] {cm_path}")
    print(f"[save] {csv_path}")

if __name__ == "__main__":
    main()
