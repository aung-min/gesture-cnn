# src/dataset.py
from pathlib import Path
from typing import Tuple, List
import os

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASS_NAMES: List[str] = []

def _build_transforms(img_size: int):
    # Lightweight, stable transforms for hand gestures
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf

def _count_images(root: Path) -> int:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)

def make_loaders(
    data_dir: str,
    img_size: int,
    batch:       int,
    workers:     int | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Expects:
      data_dir/
        train/<class>/*.png
        val/<class>/*.png
        test/<class>/*.png
    """
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir   = root / "val"
    test_dir  = root / "test"

    print(f"[dataset] data_dir={root.resolve()}")
    print(f"[dataset] counts -> train={_count_images(train_dir)}, "
          f"val={_count_images(val_dir)}, test={_count_images(test_dir)}")

    train_tf, eval_tf = _build_transforms(img_size)

    train_set = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_set   = datasets.ImageFolder(str(val_dir),   transform=eval_tf)
    test_set  = datasets.ImageFolder(str(test_dir),  transform=eval_tf)

    global CLASS_NAMES
    CLASS_NAMES.clear()
    CLASS_NAMES.extend(train_set.classes)
    print(f"[dataset] classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")

    # Reasonable default workers on Windows; tune up if stable
    if workers is None:
        cpu = os.cpu_count() or 4
        workers = max(2, min(8, cpu // 2))

    common_dl_kwargs = dict(batch_size=batch, num_workers=workers,
                            pin_memory=True, persistent_workers=True)

    train_loader = DataLoader(train_set, shuffle=True,  **common_dl_kwargs)
    val_loader   = DataLoader(val_set,   shuffle=False, **common_dl_kwargs)
    test_loader  = DataLoader(test_set,  shuffle=False, **common_dl_kwargs)

    if len(train_set) == 0:
        raise RuntimeError(f"[dataset] Train set is empty at: {train_dir}")

    return train_loader, val_loader, test_loader
