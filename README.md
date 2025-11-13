
---

# `README`

---
# Gesture-CNN (LeapGest) — Train in ≤ 30 minutes on RTX 5070

Quickstart — Dependencies & Running  
(Please also refer to https://github.com/aung-min/gesture-cnn.git)

---

## 1) Prereqs

- Windows 10/11  
- Python 3.10–3.11 (recommended 3.11)  
- (Optional, faster) NVIDIA GPU with CUDA-12.8-capable driver  

---

## 2) Create & activate a virtual environment

```powershell
python -m venv .venv
```

(Optional — only if running scripts is disabled)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate:

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 3) Install PyTorch (choose ONE)

### GPU (CUDA 12.x) build — recommended

```powershell
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### CPU-only build

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Verify CUDA:

#### GPU Verification (Recommended Step)
After installing PyTorch, verify that CUDA is detected correctly:

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Torch CUDA:', getattr(torch.version,'cuda',None)); print('Device:', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))"
```

#### Expected Output (if GPU is active)

```
CUDA available: True
Torch CUDA: 12.8
Device: NVIDIA GeForce RTX 5070 Laptop GPU
```

If `CUDA available: False` appears:
- You may have installed the CPU-only PyTorch wheel.
- Or your GPU driver is outdated.
- Reinstall with the correct CUDA version for your hardware.

---

## 4) Install project dependencies

```powershell
pip install -r requirements.txt
```

`requirements.txt` includes:  
opencv-python, albumentations, matplotlib, torchmetrics, tqdm, kaggle, etc.  
(PyTorch installed separately above.)

---

## 5) Get the dataset (LeapGest)

### `Option A` — Kaggle API

1. Place your Kaggle token at:

```
%USERPROFILE%\.kaggle\kaggle.json
```

2. Create data folder:

```powershell
mkdir data
```

3. Download:

```powershell
kaggle datasets download -d gti-upm/leapgestrecog -p data/ -w
```

`⚠` Kaggle on Windows may ignore `-p data/` and save to project root.  
If so, move it:

```powershell
if ((Test-Path ".\leapgestrecog.zip") -and (Test-Path ".\data")) {
    Move-Item ".\leapgestrecog.zip" ".\data\"
}
```

4. Unzip:

```powershell
powershell -Command "Expand-Archive -Path data\leapgestrecog.zip -DestinationPath data -Force"
```

You should now have:

```
data\leapGestRecog\00 ... 09
```

### `Option B` — Manual download

Download the ZIP from Kaggle and unzip into:

```
data\leapGestRecog\00 ... 09
```

---

## Split into train/val/test

```powershell
python -m src.prepare_gestures_split --src data/leapgestrecog --dst data/gestures
```

Creates:

```
data\gestures\train
data\gestures\val
data\gestures\test
```

---

## 6) Run ablation (baseline results + CSV logs)

#### Full ablation set (all 3 configs)

```powershell
python -m src.ablation --data_dir data/gestures --out runs/ablation_gpu.csv
```

Outputs:

- checkpoints → `runs\models\*.pt`
- per-epoch logs → `runs\logs\model_img.csv`
- summary table → `runs\ablation_gpu.csv`

#### Single custom run

```powershell
python -m src.ablation --data_dir data/gestures --out runs/ablation_gui.csv `
  --model cnn --img_size 96 --epochs 10 --batch 128 --lr 0.0003
```

---

## 7) Evaluate on test set (confusion matrix + per-class F1)

```powershell
python -m src.eval_test --data_dir data/gestures --ckpt runs\models\mobilenetv2_160.pt
```

Outputs:

```
runs\confusion_matrix.png
```

Plus printed overall accuracy, macro-F1, per-class F1.

---



## 8) Charts & Figures for report

#### One-shot figure generator (recommended)

```powershell
python -m src.make_all_figs
```

Generates all key plots into:

```
runs\figs\
```
---

## 9) Gesture Tester

To Test `Auto-Play validation images`.

Example (PowerShell one-line):

```powershell
python -m src.gesture_tester --ckpt .\runs\models\mobilenetv2_160.pt --dir data\gestures\test --auto --loop --delay 0.001 --topk 3 --mirror --roi 0.9
```

🎥 Press **q** or **ESC** to exit.

---


---


# `End of README`
