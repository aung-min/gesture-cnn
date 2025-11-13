# src/make_all_figs.py
import os, subprocess, sys, shutil

def run(cmd):
    print(">>", cmd)
    rc = subprocess.call(cmd, shell=True)
    if rc:
        print(f"[error] Command failed with code {rc}: {cmd}")
        sys.exit(rc)

def banner(text, width=62):
    line_top = "┏" + "━"*width + "┓"
    line_bot = "┗" + "━"*width + "┛"
    mid = f"┃ {text.center(width-2)} ┃"
    print(line_top); print(mid); print(line_bot)

def main():
    # ── Banner ───────────────────────────────────────────────────────────────────
    banner("ploting figure and creating csv files")

    # ── (1) Ablation plots ───────────────────────────────────────────────────────
    run('python -m src.plot_ablation --csv "runs\\ablation_gpu.csv"')

    # ── (2) Training curves (assumes your plotter scans runs/) ───────────────────
    run("python -m src.plot_training_curves")

    # ── (3) Test eval for all models (confusion + per-class F1 CSV) ─────────────
    models = [
        {"ckpt": r"runs\models\cnn_96.pt",          "tag": "cnn_96"},
        {"ckpt": r"runs\models\cnn_128.pt",         "tag": "cnn_128"},
        {"ckpt": r"runs\models\mobilenetv2_160.pt", "tag": "mobilenetv2_160"},
    ]
    data_dir = r"data\gestures"
    outdir = r"runs\figs"

    for m in models:
        run(f'python -m src.eval_test --data_dir "{data_dir}" --ckpt "{m["ckpt"]}" --outdir "{outdir}" --tag "{m["tag"]}"')

    # ── (4) Per-class F1 bar charts for each model (sorted) ──────────────────────
    for m in models:
        csv_path = os.path.join(outdir, f'per_class_f1_{m["tag"]}.csv')
        png_out  = os.path.join(outdir, f'per_class_f1_{m["tag"]}.png')
        run(f'python -m src.plot_perclass_f1 --csv "{csv_path}" --out "{png_out}" --sort')

    print("✅ All figures generated in runs/figs")

if __name__ == "__main__":
    main()
