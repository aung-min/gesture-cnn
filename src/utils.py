# src/utils.py
import os, random, warnings, numpy as np, torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _print_gpu_banner(name, mem_total_gb):
    w = 60
    print("┏" + "━"*w + "┓")
    print(f"┃  GPU ACTIVE: {name[:w-14].ljust(w-14)}┃")
    print(f"┃  VRAM Total:  {mem_total_gb:>5.1f} GB{' '*(w-23)}┃")
    print(f"┃  Mode: MAX PERFORMANCE (TF32 Enabled){' '*(w-38)}┃")
    print("┗" + "━"*w + "┛")

def device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)

        # Enable TF32 using new API (PyTorch 2.9+)
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            torch.backends.cudnn.conv.fp32_precision = "tf32"
        except Exception:
            # Fall back for older PyTorch
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        torch.backends.cudnn.benchmark = True

        # Silence leftover warnings from transitional code
        warnings.filterwarnings(
            "ignore",
            message="Please use the new API settings to control TF32 behavior",
        )

        _print_gpu_banner(name, mem_total)
        return torch.device("cuda")

    print("[device] Using CPU (no CUDA GPU detected)")
    return torch.device("cpu")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
