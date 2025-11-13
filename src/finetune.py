import argparse, os, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch import amp
from .model import build_model
from .utils import device, ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--extra_dir", required=True, help="data/gestures_extra")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=96)
    args = ap.parse_args()

    d = device()
    ckpt = torch.load(args.base_ckpt, map_location=d)
    model_name = ckpt["model_name"]; img_size = int(ckpt["img_size"])
    class_names = ckpt.get("class_names", None)

    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    tf_val = tf_train

    train_ds = datasets.ImageFolder(os.path.join(args.extra_dir, "train"), tf_train)
    val_ds   = datasets.ImageFolder(os.path.join(args.extra_dir, "val"), tf_val)
    if class_names is None: class_names = train_ds.classes
    n_classes = len(class_names)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(model_name, num_classes=n_classes).to(d)
    model.load_state_dict(ckpt["state_dict"], strict=False)

    # freeze backbone for quick head tuning (works for MobileNetV2)
    for name, p in model.named_parameters():
        if "classifier" not in name and "fc" not in name:
            p.requires_grad_(False)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scaler = amp.GradScaler('cuda') if torch.cuda.is_available() else amp.GradScaler()

    best_f1 = -1.0
    for ep in range(1, args.epochs+1):
        # train
        model.train(); run=0.0
        for x,y in train_loader:
            x,y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                logits = model(x); loss = criterion(logits,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
        print(f"[finetune] epoch {ep} train_loss={run/len(train_loader):.4f}")

        # val (simple accuracy)
        model.eval(); correct=tot=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(d), y.to(d)
                with amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                    logits = model(x)
                pred = logits.argmax(1); correct += (pred==y).sum().item(); tot += y.numel()
        acc = correct/tot
        print(f"[finetune] epoch {ep} val_acc={acc:.4f}")

    out = os.path.join("runs","models", f"{model_name}_{img_size}_finetuned.pt")
    ensure_dir(os.path.dirname(out))
    torch.save({"model_name": model_name, "img_size": img_size,
                "state_dict": model.state_dict(), "class_names": class_names}, out)
    print(f"[save] {out}")

if __name__ == "__main__":
    main()
