"""
Measures how well validation-set performance predicts test-set performance
across a hyperparameter sweep.

`main.py` evaluates and logs both val ("Best <metric>") and test ("Test <metric>")
performance for every run, including tuning-sweep runs (see `register_record` in
`utils/utils.py`). This means a sweep's `.xls` records file already contains, per
hyperparameter config, both numbers -- so we can directly check whether picking
hyperparameters by val loss would also have picked a good test loss.

Usage:
    python val_test_correlation.py output/AppliancesEnergy_LADAA_TUNING2.xls
    python val_test_correlation.py sweep_a.xls sweep_b.xls --labels "random split" "temporal split"
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def load_sweep(path, metric="loss"):
    """Loads a tuning-sweep .xls records file, returning val/test metric arrays and names."""
    df = pd.read_excel(path, engine="xlrd")
    # `test_best.py` / `append_mean_std` append summary rows at the bottom of some
    # files (Timestamp == "MEAN"/"STD"); drop those, they aren't individual configs.
    if "Timestamp" in df.columns:
        df = df[~df["Timestamp"].isin(["MEAN", "STD"])]

    val_col = f"Best {metric}"
    test_col = f"Test {metric}"
    for col in (val_col, test_col):
        if col not in df.columns:
            raise ValueError(
                f"'{col}' not found in {path}. Available columns: {list(df.columns)}"
            )

    val = pd.to_numeric(df[val_col], errors="coerce")
    test = pd.to_numeric(df[test_col], errors="coerce")
    names = df["Name"] if "Name" in df.columns else pd.Series([""] * len(df))

    keep = val.notna() & test.notna()
    n_dropped = (~keep).sum()
    if n_dropped:
        print(f"[{os.path.basename(path)}] dropping {n_dropped} row(s) with missing val/test metric")

    return val[keep].to_numpy(), test[keep].to_numpy(), names[keep].tolist()


def report(label, val, test, names, rmse=False):
    n = len(val)
    print(f"\n=== {label} ({n} configs) ===")
    if n < 3:
        print("Too few configs to compute a meaningful correlation; skipping stats.")
        return

    if rmse:
        val, test = np.sqrt(val), np.sqrt(test)

    sr, sp = spearmanr(val, test)
    pr, pp = pearsonr(val, test)
    print(f"Spearman r = {sr:.3f} (p={sp:.3f})   Pearson r = {pr:.3f} (p={pp:.3f})")

    best_val_idx = int(np.argmin(val))
    test_rank = int((test <= test[best_val_idx]).sum())  # 1 = best test score among all configs
    print(
        f"Config with BEST val loss: '{names[best_val_idx]}' "
        f"(val={val[best_val_idx]:.4g}, test={test[best_val_idx]:.4g}) "
        f"-> ranks #{test_rank}/{n} on test (1 = best test score)"
    )

    best_test_idx = int(np.argmin(test))
    if best_test_idx != best_val_idx:
        print(
            f"Config with BEST test loss: '{names[best_test_idx]}' "
            f"(val={val[best_test_idx]:.4g}, test={test[best_test_idx]:.4g}) "
            f"-- would NOT have been selected by val"
        )
    return sr, pr


def plot(all_data, out_path, metric_label):
    plt.figure(figsize=(6, 6))
    for label, val, test, _ in all_data:
        plt.scatter(val, test, label=label, alpha=0.75)
    plt.xlabel(f"Val {metric_label}")
    plt.ylabel(f"Test {metric_label}")
    plt.title("Val vs. test performance across hyperparameter configs")
    if len(all_data) > 1:
        plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved scatter plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records_files", nargs="+", help="One or more tuning-sweep .xls records files.")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend label per file (default: filename).")
    parser.add_argument("--metric", default="loss", help="Metric name as logged (default: 'loss', -> 'Best loss'/'Test loss' columns).")
    parser.add_argument("--rmse", action="store_true", help="Take sqrt of the metric before correlating (loss is logged as MSE).")
    parser.add_argument("--out", default=None, help="Output PNG path (default: alongside first records file).")
    args = parser.parse_args()

    labels = args.labels if args.labels else [os.path.basename(f) for f in args.records_files]
    assert len(labels) == len(args.records_files), "--labels must match number of records_files"

    all_data = []
    for label, path in zip(labels, args.records_files):
        val, test, names = load_sweep(path, metric=args.metric)
        report(label, val, test, names, rmse=args.rmse)
        all_data.append((label, np.sqrt(val) if args.rmse else val, np.sqrt(test) if args.rmse else test, names))

    out_path = args.out or os.path.splitext(args.records_files[0])[0] + "_val_test_correlation.png"
    plot(all_data, out_path, metric_label=("RMSE" if args.rmse else args.metric))
