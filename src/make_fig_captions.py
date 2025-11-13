# src/make_fig_captions.py
import argparse, os, glob, csv, re, datetime
from pathlib import Path

def load_best_from_ablation(ablation_csv):
    if not ablation_csv or not os.path.isfile(ablation_csv):
        return None
    rows=[]
    with open(ablation_csv, newline="") as f:
        r=csv.DictReader(f)
        for row in r:
            row["test_acc"]=float(row["test_acc"])
            row["test_macroF1"]=float(row["test_macroF1"])
            rows.append(row)
    if not rows: return None
    best = max(rows, key=lambda r: (r["test_macroF1"], r["test_acc"]))
    return {
        "label": f"{best['model']}@{best['img_size']}",
        "acc": best["test_acc"],
        "f1": best["test_macroF1"],
        "train_time": best.get("train_time_sec","")
    }

def load_per_class_f1(csv_path="runs/figs/per_class_f1.csv"):
    if not os.path.isfile(csv_path): return None
    data=[]
    with open(csv_path, newline="", encoding="utf-8") as f:
        r=csv.DictReader(f)
        for row in r:
            data.append((row["class"], float(row["f1"])))
    if not data: return None
    data.sort(key=lambda x: x[1])
    worst = data[0]
    best  = data[-1]
    return {"worst": worst, "best": best}

def human(s):
    return s.replace("_"," ").replace("-"," ").strip().capitalize()

def caption_line(style, num, title, desc):
    # style: "eng" (bold below the figure) or "apa" (number+title above)
    if style == "apa":
        # APA7: Figure X (bold) on its own line, Title in italics on next line. Note: below if needed.
        return (
            f"Figure {num}\n"
            f"*{title}*\n"
            f"{desc}\n"
        )
    else:
        # ENG: Bold caption text below figure line (matches your course convention)
        return f"**Figure {num}. {title}.** {desc}\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default="runs/figs", help="Folder with output figures")
    ap.add_argument("--ablation_csv", default=None, help="e.g., runs/ablation_gpu.csv")
    ap.add_argument("--style", choices=["eng","apa"], default="eng")
    ap.add_argument("--start", type=int, default=1, help="Starting figure number")
    ap.add_argument("--out", default="runs/figs/fig_captions.txt")
    args = ap.parse_args()

    Path(args.figdir).mkdir(parents=True, exist_ok=True)

    best = load_best_from_ablation(args.ablation_csv) if args.ablation_csv else None
    pc = load_per_class_f1()

    figs = []
    # We’ll list known figures in a nice order
    for name in ["ablation_acc_f1.png", "ablation_train_time.png",
                 "confusion_matrix.png", "per_class_f1.png"]:
        p = os.path.join(args.figdir, name)
        if os.path.isfile(p): figs.append(p)

    # then add all training curves
    figs += sorted(glob.glob(os.path.join(args.figdir, "*_loss.png")))
    figs += sorted(glob.glob(os.path.join(args.figdir, "*_val_curves.png")))

    if not figs:
        raise SystemExit(f"No figures found in {args.figdir}")

    lines=[]
    num = args.start

    today = datetime.date.today().isoformat()

    for fp in figs:
        fn = os.path.basename(fp)

        if fn == "ablation_acc_f1.png":
            title = "Ablation results: test accuracy vs. macro-F1"
            if best:
                desc = (f"Comparison across architectures and input sizes. "
                        f"Best configuration was {best['label']} "
                        f"(Acc={best['acc']:.4f}, Macro-F1={best['f1']:.4f}). "
                        f"Figure exported on {today}.")
            else:
                desc = f"Comparison across architectures and input sizes. Figure exported on {today}."
            lines.append(caption_line(args.style, num, title, desc)); num += 1

        elif fn == "ablation_train_time.png":
            title = "Ablation results: training time per configuration"
            extra = f" Best: {best['label']} took {best['train_time']} s." if (best and best.get("train_time")) else ""
            desc = f"Wall-clock training time (seconds) for each configuration.{extra} Figure exported on {today}."
            lines.append(caption_line(args.style, num, title, desc)); num += 1

        elif fn == "confusion_matrix.png":
            title = "Confusion matrix on test set"
            desc = ("Normalized confusion matrix for the selected model illustrating class-wise agreement "
                    "between predictions and ground truth. Darker diagonal indicates higher per-class accuracy. "
                    f"Figure exported on {today}.")
            lines.append(caption_line(args.style, num, title, desc)); num += 1

        elif fn == "per_class_f1.png":
            title = "Per-class F1 scores (test set)"
            if pc:
                desc = (f"Bar chart of F1 by class. Best: {pc['best'][0]} ({pc['best'][1]:.2f}); "
                        f"Worst: {pc['worst'][0]} ({pc['worst'][1]:.2f}). "
                        f"Figure exported on {today}.")
            else:
                desc = f"Bar chart of F1 by class. Figure exported on {today}."
            lines.append(caption_line(args.style, num, title, desc)); num += 1

        elif fn.endswith("_loss.png"):
            m = re.match(r"(.+)_loss\.png", fn)
            label = m.group(1) if m else fn.replace("_loss.png","")
            title = f"Training loss per epoch — {label}"
            desc = (f"Cross-entropy loss trend during training for the {label} configuration. "
                    "Lower is better. Figure exported on {today}.").format(today=today)
            lines.append(caption_line(args.style, num, title, desc)); num += 1

        elif fn.endswith("_val_curves.png"):
            m = re.match(r"(.+)_val_curves\.png", fn)
            label = m.group(1) if m else fn.replace("_val_curves.png","")
            title = f"Validation accuracy and macro-F1 per epoch — {label}"
            desc = ("Validation accuracy and macro-F1 across epochs for the selected configuration. "
                    "Macro-F1 emphasizes balanced performance across classes. Figure exported on {today}.").format(today=today)
            lines.append(caption_line(args.style, num, title, desc)); num += 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✅ Captions written to {args.out}")
    print(f"   Style: {args.style} | Start#: {args.start}")
    print(f"   Figures found: {len(figs)}")

if __name__ == "__main__":
    main()
