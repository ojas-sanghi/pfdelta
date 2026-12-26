"""Compare two results_mean_std.json files (e.g. before and after a fix).

Usage:
    python scripts/compare_generalization_results.py \
        --old results/generalization/results_mean_std.json \
        --new results/generalization/results_mean_std_fixed.json \
        --csv results/generalization/compare_old_vs_fixed.csv

For every leaf and test label present in both files it reports the mean over
seeds of each metric, old vs new, and the new/old ratio. It also checks that
results which the normalization fix should not touch are unchanged: every
CANOS leaf, and task 3.1 results on the grid the model was trained on.
"""

import argparse
import csv
import json
from pathlib import Path

METRICS = ["PBL Mean", "PBL Max"]
TASK_TRAIN_CASES = {
    "task32": ["case14", "case30", "case57"],
    "task33": ["case118", "case500"],
}


def split_cases(case_name):
    """'case30_57_118' -> ['case30', 'case57', 'case118']."""
    parts = case_name.split("_")
    return [parts[0]] + ["case" + p for p in parts[1:]]


def train_cases(leaf):
    """Training grids of a leaf such as 'normal.pbl.task31.powerflownet.case118'."""
    parts = leaf.split(".")
    task = next(p for p in parts if p.startswith("task"))
    if task in TASK_TRAIN_CASES:
        return TASK_TRAIN_CASES[task]
    return split_cases(parts[-1])


def label_case(label):
    """'case500_n-1' -> 'case500'; 'case30_57_118_combined_cases' -> None (pooled)."""
    if label.endswith("_combined_cases"):
        return None
    return label.split("_")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="relative tolerance for 'unchanged' checks")
    args = parser.parse_args()

    old = json.loads(args.old.read_text())
    new = json.loads(args.new.read_text())

    rows, problems = [], []
    for leaf in sorted(set(old) & set(new)):
        model = leaf.split(".")[-2] if leaf.split(".")[-1].startswith("case") else leaf.split(".")[-1]
        trained_on = train_cases(leaf)
        # Older leaves carry one label per case ("case500"); current ones carry
        # per-grid-type labels plus "case500_combined". Pair those up.
        pairs = [(lab, lab) for lab in old[leaf] if lab in new[leaf]]
        pairs += [(lab, f"{lab}_combined") for lab in old[leaf]
                  if lab not in new[leaf] and f"{lab}_combined" in new[leaf]]
        for label, new_label in sorted(pairs):
            case = label_case(label)
            in_dist = case is None or case in trained_on
            for metric in METRICS:
                if metric not in old[leaf][label] or metric not in new[leaf][new_label]:
                    continue
                o = old[leaf][label][metric]["mean"]
                n = new[leaf][new_label][metric]["mean"]
                ratio = n / o if o else float("nan")
                rows.append({
                    "leaf": leaf, "model": model, "label": new_label,
                    "old_label": label,
                    "in_distribution": in_dist, "metric": metric,
                    "old": o, "new": n, "ratio_new_over_old": ratio,
                })
                # Only like-for-like labels can be required to match exactly.
                must_match = label == new_label and (
                    model == "canos" or ("task31" in leaf and in_dist))
                if must_match and abs(n - o) > args.rtol * max(abs(o), 1e-12):
                    problems.append(f"{leaf} {label} {metric}: old {o:.6g} new {n:.6g}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.csv}")

    # Short summary: ratio range of PBL Mean on held-out grids, per model
    for model in sorted({r["model"] for r in rows}):
        ood = [r["ratio_new_over_old"] for r in rows
               if r["model"] == model and r["metric"] == "PBL Mean"
               and not r["in_distribution"] and r["label"].endswith("_combined")]
        if ood:
            ood.sort()
            print(f"{model:13s} held-out PBL Mean new/old: min {ood[0]:.3g}, "
                  f"median {ood[len(ood) // 2]:.3g}, max {ood[-1]:.3g} ({len(ood)} cells)")

    if problems:
        print(f"\n{len(problems)} results that should be unchanged differ:")
        for p in problems[:50]:
            print("  " + p)
    else:
        print("\nSanity check passed: CANOS and task 3.1 in-distribution results are unchanged.")


if __name__ == "__main__":
    main()
