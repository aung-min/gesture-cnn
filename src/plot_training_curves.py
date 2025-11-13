# src/plot_training_curves.py
import argparse, glob, os, csv
import matplotlib.pyplot as plt

def load_log(path):
    ep, tl, va, vf = [], [], [], []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            ep.append(int(row["epoch"]))
            tl.append(float(row["train_loss"]))
            va.append(float(row["val_acc"]))
            vf.append(float(row["val_f1"]))
    return ep, tl, va, vf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="runs/logs")
    ap.add_argument("--outdir", default="runs/figs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    logs = sorted(glob.glob(os.path.join(args.logdir, "*.csv")))
    if not logs:
        raise SystemExit(f"No logs found in {args.logdir}")

    # One figure per run
    for lp in logs:
        name = os.path.splitext(os.path.basename(lp))[0]  # e.g., mobilenetv2_160
        ep, tl, va, vf = load_log(lp)

        # Train loss
        plt.figure(figsize=(6,3.5))
        plt.plot(ep, tl, marker="o")
        plt.xlabel("Epoch"); plt.ylabel("Train Loss"); plt.title(f"{name} — Train Loss")
        out = os.path.join(args.outdir, f"{name}_loss.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print("[save]", out)

        # Val acc / val F1
        plt.figure(figsize=(6,3.5))
        plt.plot(ep, va, marker="o", label="Val Acc")
        plt.plot(ep, vf, marker="o", label="Val Macro-F1")
        plt.xlabel("Epoch"); plt.ylabel("Score"); plt.title(f"{name} — Validation Curves")
        plt.ylim(0,1.05); plt.legend()
        out = os.path.join(args.outdir, f"{name}_val_curves.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print("[save]", out)

if __name__ == "__main__":
    main()
