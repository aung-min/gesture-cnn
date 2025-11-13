# =========================
# src/gradcam.py
# =========================
from __future__ import annotations
import argparse, os, random
import torch
import cv2
import numpy as np
from captum.attr import LayerGradCam
from torchvision.transforms.functional import to_tensor
from .model import SmallGestureCNN
from .dataset import CLASS_NAMES
from .utils import device, ensure_dir


def overlay_heatmap(img_bgr, heatmap):
    heatmap = cv2.resize(heatmap, (img_bgr.shape[1], img_bgr.shape[0]))
    heatmap = (255 * (heatmap - heatmap.min()) / (heatmap.ptp() + 1e-8)).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)


def run(args):
    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model = SmallGestureCNN(num_classes=len(CLASS_NAMES)).to(d)
    model.load_state_dict(ckpt['model'])
    model.eval()

    # Pick a few random images from dataset folder structure
    ensure_dir(args.out)
    for cls in range(3):  # just a few examples
        folder = os.path.join(args.data_dir, f"{cls:02d}")
        samples = [os.path.join(folder, p) for p in os.listdir(folder) if p.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not samples:
            continue
        p = random.choice(samples)
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        img_resized = cv2.resize(img_rgb, (ckpt.get('img_size', 128), ckpt.get('img_size', 128)))
        x = to_tensor(img_resized).unsqueeze(0).to(d)

        # Grad-CAM on last conv layer
        target_layer = model.features[6]  # Conv2d(64,128,3)
        lgc = LayerGradCam(model, target_layer)
        logits = model(x)
        pred = logits.argmax(1).item()
        attr = lgc.attribute(x, target=pred)
        heat = attr.squeeze().sum(0).detach().cpu().numpy()
        vis = overlay_heatmap(img_bgr=cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR), heatmap=heat)
        outp = os.path.join(args.out, f"gradcam_cls{pred}_{os.path.basename(p)}")
        cv2.imwrite(outp, vis)
        print("Saved", outp)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--img_size', type=int, default=128)
    ap.add_argument('--out', type=str, default='report/gradcam')
    args = ap.parse_args()
    run(args)