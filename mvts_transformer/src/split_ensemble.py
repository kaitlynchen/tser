"""
Ensembles the test predictions of several runs and compares against the individual members.

Each run of `main.py` saves its best-checkpoint test predictions to
`<run_dir>/predictions/test_predictions.npz`. Members may differ in the train/val split
(`--cv_num_folds/--cv_fold`, "split-diversity"), in the seed only, or both. Averaging their test
predictions is legitimate: every member picked its checkpoint using only its own val set, and the
fixed TEST file is never used for selection.

Usage:
    python split_ensemble.py output/SPLITENS_AppliancesEnergy/cv output/SPLITENS_AppliancesEnergy/seeds
(each argument is a directory containing run subdirectories; one ensemble is reported per directory)
"""
import argparse
import glob
import os

import numpy as np


def load_members(sweep_dir):
    paths = sorted(glob.glob(os.path.join(sweep_dir, "*", "predictions", "test_predictions.npz")))
    preds, targets = [], None
    for p in paths:
        d = np.load(p)
        if targets is None:
            targets = d["targets"]
        else:
            assert np.allclose(targets, d["targets"]), f"test targets differ in {p}"
        preds.append(d["predictions"])
    return np.stack(preds, axis=0) if preds else None, targets


def report(sweep_dir):
    preds, targets = load_members(sweep_dir)
    if preds is None:
        print(f"[{sweep_dir}] no test_predictions.npz found")
        return
    mse = lambda p: float(np.mean((p - targets) ** 2))
    member = np.array([mse(p) for p in preds])
    ens = mse(preds.mean(axis=0))
    # average pairwise correlation of member errors: lower => averaging cancels more noise
    errs = preds - targets
    corr = np.corrcoef(errs)
    off_diag = corr[~np.eye(len(corr), dtype=bool)].mean() if len(corr) > 1 else float("nan")
    print(f"\n=== {sweep_dir}  ({len(preds)} members) ===")
    print("member test RMSE: " + " ".join(f"{np.sqrt(m):.3f}" for m in member))
    print(f"member mean RMSE {np.sqrt(member).mean():.3f} (std {np.sqrt(member).std(ddof=1) if len(member) > 1 else float('nan'):.3f}), "
          f"best member {np.sqrt(member.min()):.3f}")
    print(f"ENSEMBLE test RMSE {np.sqrt(ens):.3f}   (mean member MSE {member.mean():.4f} -> ensemble MSE {ens:.4f})")
    print(f"mean pairwise correlation of member errors: {off_diag:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dirs", nargs="+")
    for d in parser.parse_args().sweep_dirs:
        report(d)
