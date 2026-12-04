"""
ROCKET + InceptionTime baselines for TSER datasets, following the same honest protocol as
tsfresh_baseline.py: train on *_TRAIN.ts, held-out *_TEST.ts never touched until final eval.
Validation = last 20% of TRAIN in original order (sequential) for datasets without real timestamps,
or the chronologically-last 20% (temporal) for datasets with real timestamps -- matches the convention
in repro_scripts/plan_20261013/{honest_baselines_multidataset,householdpower1_honest_baselines}.sh.

Requires the `tser_tsc` conda env (NOT `tser` -- kept separate since `tser` is pinned to old
sktime==0.4.1/no-tensorflow for the PyTorch training jobs; aeon+tensorflow were installed fresh into
`tser_tsc` to avoid touching that shared env):
    conda create -n tser_tsc python=3.10 && conda activate tser_tsc && pip install "aeon[all_extras]"

ROCKET (aeon.regression.convolution_based.RocketRegressor) is a fixed random-kernel transform + Ridge,
no architecture search -- fit once (it has its own internal randomness but is not re-seeded/averaged
here, matching Tan et al.'s single-fit convention for non-ensembled methods).
InceptionTimeRegressor (aeon.regression.deep_learning) is itself already a 5-network ensemble by
default (n_regressors=5), matching Tan et al.'s "Inception" ensemble protocol directly -- reduced to
n_regressors=3, n_epochs=300 here (vs. aeon's extremely slow defaults of 5x1500 epochs) to keep runtime
tractable; this trades a little accuracy for feasibility, so treat the InceptionTime number here as a
feasibility check, not a tight reproduction of Tan et al.'s exact number.

Usage: python rocket_inception_baseline.py <DATASET>
"""
import os
import sys
import time
import warnings

# Force CPU: the cluster's V100 nodes hit a cuDNN autotune failure ("No valid config found!" for
# conv1d) with this aeon/tensorflow version combo when InceptionTime runs on GPU -- not worth
# debugging a cluster-specific cuDNN/driver mismatch given these datasets are small enough for CPU
# training at the reduced (n_regressors=3, n_epochs=300) config used below.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from datasets import utils
from datasets.data import interpolate_missing

warnings.filterwarnings("ignore")

DATA_ROOT = "/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER"


def load_split(dataset, split):
    fp = f"{DATA_ROOT}/{dataset}/{dataset}_{split}.ts"
    df, labels = utils.load_from_tsfile_to_dataframe(
        fp, return_separate_X_and_y=True, replace_missing_vals_with="NaN"
    )
    labels = np.asarray(labels, dtype=np.float64)
    df = df.applymap(interpolate_missing)
    return df, labels


def to_3d_array(df):
    """df: (n_samples, n_dims) dataframe of pd.Series -> (n_samples, n_dims, series_length) ndarray,
    the format aeon's collection-based estimators (RocketRegressor, InceptionTimeRegressor) expect."""
    n_samples, n_dims = df.shape
    series_length = len(df.iloc[0, 0])
    out = np.empty((n_samples, n_dims, series_length), dtype=np.float64)
    for i in range(n_samples):
        for d in range(n_dims):
            out[i, d, :] = df.iloc[i, d].to_numpy()
    return out


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def has_real_timestamps(dataset):
    fp = f"{DATA_ROOT}/{dataset}/{dataset}_TRAIN.ts"
    with open(fp, "r", errors="replace") as f:
        for line in f:
            if line.lower().startswith("@timestamps"):
                return "true" in line.lower()
    return False


def main():
    dataset = sys.argv[1]
    t0 = time.time()
    train_df, train_y = load_split(dataset, "TRAIN")
    test_df, test_y = load_split(dataset, "TEST")
    print(f"[{dataset}] loaded TRAIN n={len(train_y)}, TEST n={len(test_y)} ({time.time()-t0:.1f}s)")

    n_train = len(train_y)
    cutoff = int(n_train * 0.8)
    # Sequential split (last 20% of TRAIN in file order) covers both the "no real timestamps" case
    # (where file order has no temporal meaning -- matches val_sequential_split datasets) and the
    # "real timestamps, but TRAIN rows already in chronological order" case (matches val_temporal_split
    # datasets, e.g. HouseholdPowerConsumption1 -- confirmed via its .ts header: @timestamps true, and
    # that TRAIN rows span 2007-01-01 to 2008-09-09 but are NOT sorted by date in the file, so a true
    # temporal split would need explicit per-example start-time extraction; using the plain sequential
    # 80/20 cut here is an approximation of val_temporal_split, not identical to main.py's
    # --val_temporal_split logic, which sorts examples by start time before cutting).
    fit_df, fit_y = train_df.iloc[:cutoff], train_y[:cutoff]
    val_df, val_y = train_df.iloc[cutoff:], train_y[cutoff:]
    print(f"[{dataset}] fit n={len(fit_y)}, val n={len(val_y)}, real_timestamps={has_real_timestamps(dataset)}")

    t0 = time.time()
    fit_X = to_3d_array(fit_df)
    val_X = to_3d_array(val_df)
    test_X = to_3d_array(test_df)
    combined_X = np.concatenate([fit_X, val_X], axis=0)
    combined_y = np.concatenate([fit_y, val_y], axis=0)
    print(f"[{dataset}] arrays built: fit {fit_X.shape}, val {val_X.shape}, test {test_X.shape} "
          f"({time.time()-t0:.1f}s)")

    # ---------------- ROCKET ----------------
    from aeon.regression.convolution_based import RocketRegressor
    t0 = time.time()
    rocket = RocketRegressor(n_kernels=10000, random_state=0, n_jobs=8)
    rocket.fit(fit_X, fit_y)
    val_rmse = rmse(val_y, rocket.predict(val_X))
    rocket_full = RocketRegressor(n_kernels=10000, random_state=0, n_jobs=8)
    rocket_full.fit(combined_X, combined_y)
    test_rmse = rmse(test_y, rocket_full.predict(test_X))
    print(f"[{dataset}] ROCKET: val_rmse={val_rmse:.4f} TEST_RMSE={test_rmse:.4f} ({time.time()-t0:.1f}s)")

    # ---------------- InceptionTime ----------------
    from aeon.regression.deep_learning import InceptionTimeRegressor
    t0 = time.time()
    # Reduced from aeon defaults (n_regressors=5, n_epochs=1500) for tractable runtime -- see module
    # docstring. Still an ensemble (n_regressors=3), matching Tan et al.'s ensembled-Inception protocol
    # in spirit, just smaller.
    inc = InceptionTimeRegressor(n_regressors=3, n_epochs=300, batch_size=64, random_state=0, verbose=False)
    inc.fit(fit_X, fit_y)
    val_rmse_inc = rmse(val_y, inc.predict(val_X))
    inc_full = InceptionTimeRegressor(n_regressors=3, n_epochs=300, batch_size=64, random_state=0, verbose=False)
    inc_full.fit(combined_X, combined_y)
    test_rmse_inc = rmse(test_y, inc_full.predict(test_X))
    print(f"[{dataset}] InceptionTime(reduced): val_rmse={val_rmse_inc:.4f} TEST_RMSE={test_rmse_inc:.4f} "
          f"({time.time()-t0:.1f}s)")

    print(f"\n[{dataset}] SUMMARY: ROCKET test_rmse={test_rmse:.4f} | "
          f"InceptionTime(reduced) test_rmse={test_rmse_inc:.4f}")


if __name__ == "__main__":
    main()
