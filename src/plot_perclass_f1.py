# src/plot_perclass_f1.py
import argparse, csv, os
import matplotlib.pyplot as plt

def read_f1_csv(path):
    classes, f1 = [], []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            classes.append(row["class"])
            f1.append(float(row["f1"]))
    return classes, f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/figs/per_class_f1.csv",
                    help="CSV produced by eval_test.py")
    ap.add_argument("--out", default="runs/figs/per_class_f1.png",
                    help="Output PNG path")
    ap.add_argument("--sort", action="store_true",
                    help="Sort bars by F1 ascending")
    args = ap.parse_args()

    classes, f1 = read_f1_csv(args.csv)

    if args.sort:
        idx = sorted(range(len(f1)), key=lambda i: f1[i])
        classes = [classes[i] for i in idx]
        f1      = [f1[i] for i in idx]

    plt.figure(figsize=(8, 4.6))
    x = range(len(classes))
    plt.bar(x, f1)
    plt.xticks(x, classes, rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("F1 score")
    plt.title("Per-class F1 (test set)")

    # value labels on top of bars
    for i, v in enumerate(f1):
        plt.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print("[save]", args.out)

if __name__ == "__main__":
    main()
