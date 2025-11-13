# tools/capture_dataset.py
import argparse, cv2, os, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output root, e.g., data/gestures_extra/train/01_palm")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--mirror", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    print("[capture] Press SPACE to save, Q/ESC to quit. Target:", args.count)

    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if args.mirror: frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Saved: {saved}/{args.count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord('q')]: break
        if key == 32:  # SPACE
            fn = out_dir / f"{int(time.time()*1000)}.jpg"
            cv2.imwrite(str(fn), frame)
            saved += 1
            if saved >= args.count: break
    cap.release(); cv2.destroyAllWindows()
    print(f"[done] saved={saved} → {out_dir}")

if __name__ == "__main__":
    main()
