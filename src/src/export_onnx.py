# src/export_onnx.py
import argparse, os, torch
from torchvision import transforms
from .model import build_model
from .utils import device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to saved .pt (from ablation)")
    ap.add_argument("--out",  default=None,   help="Output .onnx path (auto if omitted)")
    ap.add_argument("--opset", type=int, default=13, help="ONNX opset (13 is widely compatible)")
    ap.add_argument("--dynamic", action="store_true", help="Export with dynamic batch dimension")
    args = ap.parse_args()

    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model_name = ckpt["model_name"]; img_size = int(ckpt["img_size"])
    class_names = ckpt.get("class_names", [])
    n_classes = len(class_names) if class_names else 10  # fallback

    model = build_model(model_name, num_classes=n_classes).to(d)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Dummy input (3xHxW). If your camera path uses grayscale-to-3ch, this still matches.
    dummy = torch.randn(1, 3, img_size, img_size, device=d)

    out_path = args.out or os.path.join(
        "runs", "models", f"{model_name}_{img_size}.onnx"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if args.dynamic else None

    torch.onnx.export(
        model, dummy, out_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
    print(f"[export] ONNX saved -> {out_path}")
    print(f"[note] n_classes={n_classes}, img_size={img_size}, dynamic={bool(dynamic_axes)}")

if __name__ == "__main__":
    main()
