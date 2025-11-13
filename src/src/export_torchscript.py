# src/export_torchscript.py
import argparse, os, torch
from .model import build_model
from .utils import device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out",  default=None)
    args = ap.parse_args()

    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model_name = ckpt["model_name"]; img_size = int(ckpt["img_size"])
    class_names = ckpt.get("class_names", [])
    n_classes = len(class_names) if class_names else 10

    model = build_model(model_name, num_classes=n_classes).to(d)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    scripted = torch.jit.script(model)  # scripting > tracing (handles control flow)
    out_path = args.out or os.path.join("runs", "models", f"{model_name}_{img_size}_scripted.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scripted.save(out_path)
    print(f"[export] TorchScript saved -> {out_path}")

if __name__ == "__main__":
    main()
