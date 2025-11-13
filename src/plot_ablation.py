# src/plot_ablation.py
import argparse, csv, os
import matplotlib.pyplot as plt

def read_rows(path):
    rows=[]
    with open(path, newline="") as f:
        r=csv.DictReader(f)
        for row in r: rows.append(row)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)   # e.g., runs/ablation_gpu.csv
    ap.add_argument("--outdir", default="runs/figs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rows = read_rows(args.csv)
    labels = [f"{r['model']}@{r['img_size']}" for r in rows]
    acc = [float(r['test_acc']) for r in rows]
    f1  = [float(r['test_macroF1']) for r in rows]
    tt  = [float(r['train_time_sec']) for r in rows]

    # Acc vs F1
    plt.figure(figsize=(7,4))
    x = range(len(labels))
    plt.bar([i-0.2 for i in x], acc, width=0.4, label="Test Acc")
    plt.bar([i+0.2 for i in x], f1,  width=0.4, label="Test Macro-F1")
    plt.xticks(x, labels, rotation=0)
    plt.ylim(0,1.05)
    plt.ylabel("Score")
    plt.title("Ablation: Test Accuracy vs Macro-F1")
    plt.legend()
    out1 = os.path.join(args.outdir, "ablation_acc_f1.png")
    plt.tight_layout(); plt.savefig(out1, dpi=200)
    print("[save]", out1)

    # Train time
    plt.figure(figsize=(7,4))
    plt.bar(x, tt)
    plt.xticks(x, labels)
    plt.ylabel("Train Time (sec)")
    plt.title("Ablation: Training Time")
    out2 = os.path.join(args.outdir, "ablation_train_time.png")
    plt.tight_layout(); plt.savefig(out2, dpi=200)
    print("[save]", out2)

if __name__ == "__main__":
    main()
