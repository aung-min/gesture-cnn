#!/usr/bin/env python3
"""
prepare_gestures_split.py

Create train/val/test splits (80/10/10 by default) from the LeapGestRecog dataset
into a structure compatible with torchvision.datasets.ImageFolder.

Input (after manual unzip):
  data/leapgestrecog/<subject_id>/<gesture_name>/*.png

Output:
  data/gestures/
    train/<gesture_name>/*.png
    val/<gesture_name>/*.png
    test/<gesture_name>/*.png
"""

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# ---- optional tqdm import with safe fallback ----
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split LeapGestRecog into train/val/test for ImageFolder.")
    p.add_argument("--src", type=Path, default=Path("data/leapgestrecog"),
                   help="Path to extracted LeapGestRecog dataset root.")
    p.add_argument("--dst", type=Path, default=Path("data/gestures"),
                   help="Output root for train/val/test folders.")
    p.add_argument("--train_ratio", type=float, default=0.8, help="Train split ratio.")
    p.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for shuffling.")
    p.add_argument("--exts", type=str, default=".png,.jpg,.jpeg,.bmp",
                   help="Comma-separated list of allowed image extensions.")
    p.add_argument("--move", action="store_true",
                   help="Move files instead of copying (destructive).")
    return p.parse_args()


def collect_files_by_class(src: Path, allowed_exts: set) -> Dict[str, List[Path]]:
    """
    LeapGestRecog layout is typically:
      <src>/<subject>/<gesture_name>/*.png

    We treat the immediate parent folder of each image as the class (gesture_name).
    We skip images that live directly under subject folders (numeric dir names), if any.
    """
    files_by_cls: Dict[str, List[Path]] = defaultdict(list)

    if not src.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src}")

    for path in src.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in allowed_exts:
            continue
        cls = path.parent.name
        # Guard: if parent looks like a subject id (e.g., "00", "01"), skip
        if cls.isdigit() and len(cls) <= 3:
            continue
        files_by_cls[cls].append(path)

    if not files_by_cls:
        raise RuntimeError(
            f"No class folders found under {src}. "
            f"Expected structure like: <src>/<subject>/<gesture>/*.png"
        )
    return files_by_cls


def ensure_dirs(dst: Path, classes: List[str]) -> None:
    for split in ("train", "val", "test"):
        for cls in classes:
            (dst / split / cls).mkdir(parents=True, exist_ok=True)


def split_counts(n: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    # Clamp to avoid exceeding n due to rounding
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


# ---------------------- Pretty banners & progress ----------------------

def _box_line(width: int) -> str:
    return "┏" + "━" * width + "┓"

def _box_bottom(width: int) -> str:
    return "┗" + "━" * width + "┛"

def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - len(s))

def show_dataset_banner(src: Path, dst: Path, train: float, val: float, seed: int,
                        mode: str, n_classes: int, n_images: int, allowed_exts: List[str]) -> None:
    width = 70
    print(_box_line(width))
    print(f"┃  DATASET SPLITTER: LeapGestRecog → ImageFolders{_pad('', width-48)}┃")
    test = max(0.0, 1.0 - train - val)
    print(f"┃  Ratios:      train={train:.3f}  val={val:.3f}  test={test:.3f}{_pad('', width-49)}┃")
    print(f"┃  Seed:        {seed:<6}  Mode: {mode:<6}{_pad('', width-35)}┃")
    print(f"┃  Classes:     {n_classes:<6}  Images: {n_images:<8}{_pad('', width-39)}┃")
    print(_box_bottom(width))
    print()

def show_class_banner(cls: str, total: int, n_train: int, n_val: int, n_test: int) -> None:
    width = 60
    print("┏" + "━"*width + "┓")
    print(f"┃  Processing Class: {cls:<40}┃")
    print(f"┃  Total Images: {total:<6} Train: {n_train:<5} Val: {n_val:<5} Test: {n_test:<7}┃")
    print("┗" + "━"*width + "┛")

class _Progress:
    """Simple fallback progress bar if tqdm isn't available."""
    def __init__(self, total: int, desc: str):
        self.total = total
        self.desc = desc
        self.count = 0
        print(f"  ➜ [{desc}] 0/{total}", end="", flush=True)

    def update(self, n: int = 1):
        self.count += n
        # update inline every ~50 items to reduce spam
        if self.count % 50 == 0 or self.count == self.total:
            print(f"\r  ➜ [{self.desc}] {self.count}/{self.total}", end="", flush=True)

    def close(self):
        print()  # newline

def progress_bar(total: int, desc: str):
    """Context manager yielding an object with .update() and .close()."""
    if tqdm is not None:
        bar = tqdm(total=total, desc=f"[{desc}]", leave=False, unit="img")
        class _T:
            def update(self, n=1): bar.update(n)
            def close(self): bar.close()
        return _T()
    return _Progress(total, desc)


# ---------------------- Main ----------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    allowed_exts = {e.strip().lower() if e.strip().startswith(".") else f".{e.strip().lower()}"
                    for e in args.exts.split(",") if e.strip()}

    files_by_cls = collect_files_by_class(args.src, allowed_exts)
    classes = sorted(files_by_cls.keys())
    total_images = sum(len(v) for v in files_by_cls.values())

    # Title banner
    show_dataset_banner(
        src=args.src,
        dst=args.dst,
        train=args.train_ratio,
        val=args.val_ratio,
        seed=args.seed,
        mode=("MOVE" if args.move else "COPY"),
        n_classes=len(classes),
        n_images=total_images,
        allowed_exts=list(allowed_exts),
    )

    ensure_dirs(args.dst, classes)
    op = shutil.move if args.move else shutil.copy2

    print("Splitting and writing files...\n")

    for cls in classes:
        files = files_by_cls[cls][:]
        random.shuffle(files)
        n = len(files)
        n_train, n_val, n_test = split_counts(n, args.train_ratio, args.val_ratio)

        show_class_banner(cls, n, n_train, n_val, n_test)

        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:]
        }

        for split_name, paths in splits.items():
            out_dir = args.dst / split_name / cls
            count = len(paths)
            if count == 0:
                continue

            pb = progress_bar(count, f"{split_name.upper():5} {cls}")
            for src_path in paths:
                dst_path = out_dir / src_path.name
                # Avoid duplicate filenames across subjects by prefixing subject if collision happens
                if dst_path.exists() and dst_path.stat().st_size != src_path.stat().st_size:
                    prefix = src_path.parent.parent.name  # subject id
                    dst_path = out_dir / f"{prefix}_{src_path.name}"
                op(str(src_path), str(dst_path))
                pb.update(1)
            pb.close()
        print("")  # spacing between classes

    # Summary
    print("\nSummary by split:")
    for split in ("train", "val", "test"):
        split_total = 0
        print(f"  {split}/")
        for cls in classes:
            count = len(list((args.dst / split / cls).glob("*")))
            split_total += count
            print(f"    {cls}: {count}")
        print(f"  -> total in {split}: {split_total}")

    print(f"\nDone. Output root: {args.dst.resolve()}")


if __name__ == "__main__":
    main()
