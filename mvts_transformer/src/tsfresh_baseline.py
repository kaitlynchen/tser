"""
tsfresh-features + simple-model baseline for TSER datasets, as a direct comparison point against
the deep models (honest MLP / LADAA) tried elsewhere in this project. Protocol mirrors the "honest"
deep-model baselines in repro_scripts/plan_20261013/honest_baselines_multidataset.sh:
  - Train on *_TRAIN.ts, held-out *_TEST.ts never touched until final eval.
  - Validation: last 20% of TRAIN (in original file order) for AppliancesEnergy/BenzeneConcentration
    (--val_sequential_split equivalent, no real timestamps); same slice for BeijingPM25Quality too
    (its TRAIN rows are already in time order, so sequential == temporal here).
  - tsfresh extracts features per-channel (EfficientFCParameters), features selected/fit on TRAIN only,
    then a simple model (Ridge / HistGradientBoostingRegressor) is swept and selected by val RMSE,
    refit on train+val, evaluated once on TEST (raw label scale).

Usage: python tsfresh_baseline.py <DATASET>
    DATASET in {AppliancesEnergy, BenzeneConcentration, BeijingPM25Quality}
"""
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from datasets import utils
from datasets.data import interpolate_missing
from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute

warnings.filterwarnings("ignore")

DATA_ROOT = "/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER"
CACHE_DIR = "./tsfresh_cache"


def load_split(dataset, split):
    fp = f"{DATA_ROOT}/{dataset}/{dataset}_{split}.ts"
    df, labels = utils.load_from_tsfile_to_dataframe(
        fp, return_separate_X_and_y=True, replace_missing_vals_with="NaN"
    )
    labels = np.asarray(labels, dtype=np.float64)
    # Match the project's own preprocessing (datasets/data.py TSRegressionArchive.load_single):
    # linear-interpolate NaNs within each sample/channel series.
    df = df.applymap(interpolate_missing)
    return df, labels


def to_long_format(df):
    """df: (n_samples, n_dims) dataframe of pd.Series -> tsfresh long format
    (id, time, kind, value)."""
    n_samples, n_dims = df.shape
    frames = []
    for i in range(n_samples):
        for d, col in enumerate(df.columns):
            series = df.iloc[i, d].reset_index(drop=True)
            frames.append(
                pd.DataFrame(
                    {
                        "id": i,
                        "time": np.arange(len(series)),
                        "kind": f"dim_{d}",
                        "value": series.values,
                    }
                )
            )
    return pd.concat(frames, axis=0, ignore_index=True)


def extract(df, n_jobs=16):
    long_df = to_long_format(df)
    feats = extract_features(
        long_df,
        column_id="id",
        column_sort="time",
        column_kind="kind",
        column_value="value",
        default_fc_parameters=EfficientFCParameters(),
        n_jobs=n_jobs,
        disable_progressbar=True,
    )
    feats = feats.sort_index()
    impute(feats)
    return feats


def main():
    dataset = sys.argv[1]
    t0 = time.time()
    train_df, train_y = load_split(dataset, "TRAIN")
    test_df, test_y = load_split(dataset, "TEST")
    print(f"[{dataset}] loaded TRAIN n={len(train_y)}, TEST n={len(test_y)} ({time.time()-t0:.1f}s)")

    # Honest val split: last 20% of TRAIN, in original order (matches --val_sequential_split
    # used for AppliancesEnergy/BenzeneConcentration; BeijingPM25Quality TRAIN rows are already
    # chronologically ordered so this matches --val_temporal_split too).
    n_train = len(train_y)
    cutoff = int(n_train * 0.8)
    fit_df, fit_y = train_df.iloc[:cutoff], train_y[:cutoff]
    val_df, val_y = train_df.iloc[cutoff:], train_y[cutoff:]
    print(f"[{dataset}] fit n={len(fit_y)}, val n={len(val_y)}")

    t0 = time.time()
    # Extract on fit+val+test together (features themselves are unsupervised, same convention
    # tsfresh/TS2TabPFN use: concat train+test before extraction), then split back out.
    full_df = pd.concat([fit_df, val_df, test_df], axis=0, ignore_index=True)
    full_feats = extract(full_df)
    print(f"[{dataset}] extracted {full_feats.shape[1]} raw features ({time.time()-t0:.1f}s)")

    n_fit, n_val = len(fit_y), len(val_y)
    fit_X = full_feats.iloc[:n_fit].values
    val_X = full_feats.iloc[n_fit:n_fit + n_val].values
    test_X = full_feats.iloc[n_fit + n_val:].values
    feature_names = np.asarray(full_feats.columns)

    # Drop zero-variance columns (computed on fit only)
    col_std = fit_X.std(axis=0)
    keep = col_std > 1e-10
    fit_X, val_X, test_X = fit_X[:, keep], val_X[:, keep], test_X[:, keep]
    feature_names = feature_names[keep]
    print(f"[{dataset}] {fit_X.shape[1]} features after dropping constant columns")

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(f"{CACHE_DIR}/{dataset}.pkl", "wb") as f:
        pickle.dump(
            {
                "feature_names": feature_names,
                "fit_X": fit_X, "val_X": val_X, "test_X": test_X,
                "fit_y": fit_y, "val_y": val_y, "test_y": test_y,
            },
            f,
        )
    print(f"[{dataset}] cached raw (unscaled) features to {CACHE_DIR}/{dataset}.pkl")

    scaler = StandardScaler().fit(fit_X)
    fit_Xs, val_Xs, test_Xs = scaler.transform(fit_X), scaler.transform(val_X), scaler.transform(test_X)

    results = []

    # Ridge sweep
    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
        model = Ridge(alpha=alpha)
        model.fit(fit_Xs, fit_y)
        val_rmse = mean_squared_error(val_y, model.predict(val_Xs), squared=False)
        results.append(("ridge", {"alpha": alpha}, val_rmse))

    # HistGradientBoostingRegressor sweep
    for max_depth in [3, 5, None]:
        for max_iter in [100, 300]:
            model = HistGradientBoostingRegressor(
                max_depth=max_depth, max_iter=max_iter, random_state=0
            )
            model.fit(fit_Xs, fit_y)
            val_rmse = mean_squared_error(val_y, model.predict(val_Xs), squared=False)
            results.append(("hgb", {"max_depth": max_depth, "max_iter": max_iter}, val_rmse))

    results.sort(key=lambda r: r[2])
    print(f"\n[{dataset}] val RMSE leaderboard (top 5):")
    for kind, params, val_rmse in results[:5]:
        print(f"  {kind} {params}: val_rmse={val_rmse:.4f}")

    best_kind, best_params, best_val_rmse = results[0]

    # Refit best config on fit+val combined, evaluate once on test
    combined_X = np.concatenate([fit_Xs, val_Xs], axis=0)
    combined_y = np.concatenate([fit_y, val_y], axis=0)
    if best_kind == "ridge":
        final_model = Ridge(alpha=best_params["alpha"])
    else:
        final_model = HistGradientBoostingRegressor(
            max_depth=best_params["max_depth"], max_iter=best_params["max_iter"], random_state=0
        )
    final_model.fit(combined_X, combined_y)
    test_pred = final_model.predict(test_Xs)
    test_rmse = mean_squared_error(test_y, test_pred, squared=False)

    print(f"\n[{dataset}] SELECTED: {best_kind} {best_params} | val_rmse={best_val_rmse:.4f} | TEST RMSE={test_rmse:.4f}")

    with open(f"{CACHE_DIR}/{dataset}.pkl", "rb") as f:
        cache = pickle.load(f)
    cache["best_kind"], cache["best_params"] = best_kind, best_params
    with open(f"{CACHE_DIR}/{dataset}.pkl", "wb") as f:
        pickle.dump(cache, f)


if __name__ == "__main__":
    main()
