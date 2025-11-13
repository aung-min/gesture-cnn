# src/gesture_tester.py
import argparse, cv2, torch, time, os, pathlib, glob, sys
import numpy as np
from torchvision import transforms
from .model import build_model
from .utils import device, ensure_dir

# ------------------------- helpers -------------------------

def pick_fourcc(out_path: str) -> int:
    ext = pathlib.Path(out_path).suffix.lower()
    return cv2.VideoWriter_fourcc(*("mp4v" if ext == ".mp4" else "XVID"))

def load_images_from_dir(dir_path, patterns=("*.jpg","*.jpeg","*.png","*.bmp","*.JPG","*.PNG","*.BMP")):
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(dir_path, "**", p), recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    files.sort()
    return files

def center_crop_roi(frame, roi: float):
    """Crop a centered ROI fraction (0<roi<=1) and resize back to original size for stable display."""
    if roi >= 0.999:
        return frame, None  # no crop, no rect
    h, w = frame.shape[:2]
    new_w = max(1, int(w * roi))
    new_h = max(1, int(h * roi))
    x0 = max(0, (w - new_w) // 2)
    y0 = max(0, (h - new_h) // 2)
    x1, y1 = x0 + new_w, y0 + new_h
    cropped = frame[y0:y1, x0:x1]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return resized, (x0, y0, x1, y1)

def banner(args, ckpt_info, mode_desc: str, extra: str = ""):
    lines = []
    lines.append("┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓")
    lines.append("┃            Gesture Tester (Realtime)         ┃")
    lines.append("┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛")
    lines.append(f" Model  : {ckpt_info.get('model_name','?')}   | img_size: {ckpt_info.get('img_size','?')}   | classes: {len(ckpt_info.get('class_names',[]))}")
    lines.append(f" Ckpt   : {os.path.abspath(args.ckpt)}")
    lines.append(f" Mode   : {mode_desc}")
    lines.append(f" Top-k  : {args.topk} | Delay: {args.delay:.3f}s | Loop: {args.loop} | Auto: {args.auto}")
    lines.append(f" Mirror : {args.mirror} | FPS: {args.fps} | ROI: {args.roi:.2f}")
    if args.record:
        lines.append(f" Record : {os.path.abspath(args.record)}")
    if extra:
        lines.append(f" Info   : {extra}")
    print("\n".join(lines), flush=True)

def die(msg: str):
    print(f"❌ {msg}")
    sys.exit(1)

def validate_args(args):
    if not os.path.isfile(args.ckpt):
        die(f"Checkpoint not found: {args.ckpt}")
    if args.image and not os.path.isfile(args.image):
        die(f"Image not found: {args.image}")
    if args.dir and not os.path.isdir(args.dir):
        die(f"Folder not found: {args.dir}")
    if args.cam is not None and args.cam < 0:
        die("--cam must be >= 0")
    if args.topk < 1:
        die("--topk must be >= 1")
    if args.delay < 0:
        die("--delay must be >= 0")
    if not (0.05 <= args.roi <= 1.0):
        die("--roi must be in [0.05, 1.0]")
    if args.record:
        rec_dir = os.path.dirname(args.record) or "."
        ensure_dir(rec_dir)

# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser(description="Real-time / batch gesture tester (webcam, folder, image)")
    ap.add_argument("--ckpt", required=True, help="Model checkpoint (.pt)")
    ap.add_argument("--image", type=str, default=None, help="Single image file")
    ap.add_argument("--dir", type=str, default=None, help="Folder of images (recurses)")
    ap.add_argument("--cam", type=int, default=None, help="Webcam index (defaults to 0)")
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--auto", action="store_true", help="Auto-advance images in --dir mode")
    ap.add_argument("--delay", type=float, default=0.75, help="Seconds between frames when --auto")
    ap.add_argument("--loop", action="store_true", help="Loop through folder endlessly (with --dir)")
    ap.add_argument("--max_loops", type=int, default=None, help="Stop after N loops (with --auto)")
    ap.add_argument("--record", type=str, default=None, help="Optional output video (e.g., runs/demo.mp4)")
    ap.add_argument("--roi", type=float, default=1.0, help="Centered ROI fraction [0.05..1.0] for inference")
    args = ap.parse_args()
    validate_args(args)

    # device and checkpoint
    d = device()
    ckpt = torch.load(args.ckpt, map_location=d)
    model_name = ckpt.get("model_name", "unknown")
    img_size = int(ckpt.get("img_size", 160))
    class_names = ckpt.get("class_names", [f"class{i}" for i in range(10)])
    n_classes = len(class_names)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    model = build_model(model_name, num_classes=n_classes).to(d)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ensure_dir("runs/snaps")
    writer = None
    out_path = args.record

    def init_writer_if_needed(w, h):
        nonlocal writer
        if out_path and writer is None:
            writer = cv2.VideoWriter(out_path, pick_fourcc(out_path), float(args.fps), (w, h))
            if not writer.isOpened():
                print("⚠️  VideoWriter failed to open; recording disabled.")
                writer = None

    def preprocess_for_vis(frame):
        if args.mirror:
            frame = cv2.flip(frame, 1)
        # ROI crop for inference; keep same output size for UI
        frame_roi, rect = center_crop_roi(frame, args.roi)
        return frame, frame_roi, rect  # (original-size for display), (roi-resized for inference), (rect coords on original)

    def infer_and_overlay(frame_for_vis, frame_for_infer):
        rgb = cv2.cvtColor(frame_for_infer, cv2.COLOR_BGR2RGB)
        x = tf(rgb).unsqueeze(0).to(d)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        k = int(np.clip(args.topk, 1, n_classes))
        top_idx = probs.argsort()[-k:][::-1]
        top_label, conf = class_names[top_idx[0]], float(probs[top_idx[0]] * 100.0)
        cv2.putText(frame_for_vis, f"{top_label}: {conf:.1f}%",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if k > 1:
            for i, idx in enumerate(top_idx[1:], start=1):
                cv2.putText(frame_for_vis, f"{class_names[idx]}: {probs[idx]*100:.1f}%",
                            (10, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1)
        return frame_for_vis

    # ------------------------- IMAGE mode -------------------------
    if args.image:
        mode = f"IMAGE: {os.path.abspath(args.image)}"
        banner(args, {"model_name": model_name, "img_size": img_size, "class_names": class_names}, mode)
        frame = cv2.imread(args.image)
        if frame is None:
            die(f"Could not read image: {args.image}")
        vis, infer_in, rect = preprocess_for_vis(frame)
        h, w = vis.shape[:2]
        init_writer_if_needed(w, h)
        vis = infer_and_overlay(vis, infer_in)
        #if rect:
        #    x0,y0,x1,y1 = rect
        #    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
        if writer is not None:
            writer.write(vis); writer.release(); print(f"✅ Saved video: {out_path}")
        cv2.imshow("Gesture Tester (image)", vis)
        cv2.waitKey(0); cv2.destroyAllWindows()
        return

    # ------------------------- FOLDER mode -------------------------
    if args.dir:
        files = load_images_from_dir(args.dir)
        if not files:
            die(f"No images found in {args.dir}")
        extra = f"{len(files)} image(s) discovered"
        mode = f"FOLDER: {os.path.abspath(args.dir)}"
        banner(args, {"model_name": model_name, "img_size": img_size, "class_names": class_names}, mode, extra)

        print("[folder] Controls: space=pause/resume | n/p=next/prev | s=save | q/ESC=quit")
        auto, paused, i, loops = args.auto, not args.auto, 0, 0
        last_advance = time.time()

        while True:
            frame = cv2.imread(files[i])
            if frame is None:
                print(f"Skip unreadable: {files[i]}")
                i = (i + 1) % len(files)
                continue

            vis, infer_in, rect = preprocess_for_vis(frame)
            h, w = vis.shape[:2]
            init_writer_if_needed(w, h)
            vis = infer_and_overlay(vis, infer_in)
            #if rect:
            #    x0,y0,x1,y1 = rect
            #    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)

            x = max(10, w - 160)
            cv2.putText(vis, f"{i+1}/{len(files)}", (x, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            if writer is not None: writer.write(vis)
            cv2.imshow("Gesture Tester (folder)", vis)

            key = cv2.waitKey(1 if auto else 0) & 0xFF
            if key in [27, ord("q")]: break
            elif key in [ord("n"), 83]: i = (i + 1) % len(files); last_advance = time.time()
            elif key in [ord("p"), 81]: i = (i - 1) % len(files); last_advance = time.time()
            elif key == ord("s"):
                snap = os.path.join("runs/snaps", f"frame_{int(time.time())}.jpg")
                cv2.imwrite(snap, vis); print(f"[save] {snap}")
            elif key in [32, ord(" ")]: paused = not paused

            if auto and not paused and (time.time() - last_advance) >= max(args.delay, 0.0):
                i += 1
                if i >= len(files):
                    loops += 1
                    if args.max_loops and loops >= args.max_loops:
                        print(f"Reached max_loops={args.max_loops}, exiting.")
                        break
                    if not args.loop:
                        print("Reached end of folder (no --loop). Exiting.")
                        break
                    i = 0; print(f"[loop] Restarting folder loop #{loops + 1}")
                last_advance = time.time()

        if writer is not None:
            writer.release(); print(f"✅ Saved video: {out_path}")
        cv2.destroyAllWindows()
        return

    # ------------------------- WEBCAM mode -------------------------
    cam_index = 0 if args.cam is None else int(args.cam)
    mode = f"WEBCAM: index {cam_index}"
    banner(args, {"model_name": model_name, "img_size": img_size, "class_names": class_names}, mode)
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        die("Could not open webcam.")
    print("[webcam] Press 's' to save, 'q'/ESC to quit.")
    t0 = time.time(); frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("⚠️  Camera read failed."); break
        vis, infer_in, rect = preprocess_for_vis(frame)
        h, w = vis.shape[:2]
        init_writer_if_needed(w, h)
        vis = infer_and_overlay(vis, infer_in)
        #if rect:
        #    x0,y0,x1,y1 = rect
        #    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)

        frames += 1
        if frames >= max(1, args.fps):
            fps = frames / (time.time() - t0)
            cv2.putText(vis, f"FPS: {fps:.1f}", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            frames, t0 = 0, time.time()

        if writer is not None: writer.write(vis)
        cv2.imshow("Gesture Tester (webcam)", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord("q")]: break
        elif key == ord("s"):
            snap = os.path.join("runs/snaps", f"frame_{int(time.time())}.jpg")
            cv2.imwrite(snap, vis); print(f"[save] {snap}")

    cap.release()
    if writer is not None: writer.release(); print(f"✅ Saved video: {out_path}")
    cv2.destroyAllWindows()
    print("✅ Tester finished.")

if __name__ == "__main__":
    main()
