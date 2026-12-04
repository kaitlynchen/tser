"""
Follow-up to scratch_last_timestep_baseline.py: that sweep's model selection (by val RMSE) always
picked xgb, with suspiciously tiny val RMSE (~0.07) vs much larger TEST RMSE (~0.9) -- a sign of
overfitting on the autocorrelated sequential val split (consecutive-TRAIN-row label correlation is
0.80 here, so val rows are highly predictable from nearby fit rows via memorization, not genuine
last-timestep signal). This script isolates the BEST-BY-VAL config *within* each model family
(mlp / hgb / xgb) for the last-1-timestep-only feature (the primary Task 1 case) and reports each
family's own TEST RMSE, to see whether a less overfitting-prone family (mlp/hgb) generalizes
better than the val-selection-winning xgb.

Usage: python scratch_last1_perfamily.py
"""
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from datasets import utils
from datasets.data import interpolate_missing

warnings.filterwarnings("ignore")

from xgboost import XGBRegressor

DATASET = "BenzeneConcentration"
DATA_ROOT = "/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER"


def load_split(split):
    fp = f"{DATA_ROOT}/{DATASET}/{DATASET}_{split}.ts"
    df, labels = utils.load_from_tsfile_to_dataframe(
        fp, return_separate_X_and_y=True, replace_missing_vals_with="NaN"
    )
    labels = np.asarray(labels, dtype=np.float64)
    df = df.applymap(interpolate_missing)
    return df, labels


def to_3d_array(df):
    n_samples, n_dims = df.shape
    T = len(df.iloc[0, 0])
    out = np.empty((n_samples, n_dims, T), dtype=np.float64)
    for i in range(n_samples):
        for d in range(n_dims):
            out[i, d, :] = df.iloc[i, d].to_numpy()
    return out


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)


def main():
    t0 = time.time()
    train_df, train_y = load_split("TRAIN")
    test_df, test_y = load_split("TEST")
    print(f"loaded ({time.time()-t0:.1f}s)")

    n_train = len(train_y)
    cutoff = int(n_train * 0.8)
    fit_y, val_y = train_y[:cutoff], train_y[cutoff:]

    train_arr = to_3d_array(train_df)
    test_arr = to_3d_array(test_df)
    T = train_arr.shape[2]

    fit_X = train_arr[:cutoff, :, T - 1]
    val_X = train_arr[cutoff:, :, T - 1]
    combined_X = train_arr[:, :, T - 1]
    test_X = test_arr[:, :, T - 1]

    scaler = StandardScaler().fit(fit_X)
    fit_Xs, val_Xs = scaler.transform(fit_X), scaler.transform(val_X)
    combined_scaler = StandardScaler().fit(combined_X)
    combined_Xs, test_Xs = combined_scaler.transform(combined_X), combined_scaler.transform(test_X)

    families = {}

    # MLP
    mlp_results = []
    for hidden in [(8,), (16,), (32,), (16, 16), (32, 16), (64, 32)]:
        for alpha in [1e-4, 1e-3, 1e-2, 1e-1]:
            model = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, max_iter=3000,
                                  early_stopping=True, random_state=0)
            model.fit(fit_Xs, fit_y)
            v = rmse(val_y, model.predict(val_Xs))
            mlp_results.append(({"hidden": hidden, "alpha": alpha}, v))
    mlp_results.sort(key=lambda r: r[1])
    families["mlp"] = mlp_results[0]

    # HGB
    hgb_results = []
    for max_depth in [2, 3, 5, None]:
        for max_iter in [100, 300]:
            for lr in [0.05, 0.1]:
                model = HistGradientBoostingRegressor(max_depth=max_depth, max_iter=max_iter,
                                                        learning_rate=lr, random_state=0)
                model.fit(fit_Xs, fit_y)
                v = rmse(val_y, model.predict(val_Xs))
                hgb_results.append(({"max_depth": max_depth, "max_iter": max_iter, "lr": lr}, v))
    hgb_results.sort(key=lambda r: r[1])
    families["hgb"] = hgb_results[0]

    # XGB
    xgb_results = []
    for max_depth in [2, 3, 5]:
        for n_estimators in [100, 300]:
            for lr in [0.05, 0.1]:
                model = XGBRegressor(max_depth=max_depth, n_estimators=n_estimators,
                                      learning_rate=lr, random_state=0, verbosity=0)
                model.fit(fit_Xs, fit_y)
                v = rmse(val_y, model.predict(val_Xs))
                xgb_results.append(({"max_depth": max_depth, "n_estimators": n_estimators, "lr": lr}, v))
    xgb_results.sort(key=lambda r: r[1])
    families["xgb"] = xgb_results[0]

    print("\nBest-by-val config per family, then refit on train+val and evaluated on TEST:")
    for kind, (params, val_rmse) in families.items():
        if kind == "mlp":
            final = MLPRegressor(hidden_layer_sizes=params["hidden"], alpha=params["alpha"],
                                  max_iter=3000, early_stopping=True, random_state=0)
        elif kind == "hgb":
            final = HistGradientBoostingRegressor(max_depth=params["max_depth"], max_iter=params["max_iter"],
                                                    learning_rate=params["lr"], random_state=0)
        else:
            final = XGBRegressor(max_depth=params["max_depth"], n_estimators=params["n_estimators"],
                                  learning_rate=params["lr"], random_state=0, verbosity=0)
        final.fit(combined_Xs, train_y)
        test_rmse = rmse(test_y, final.predict(test_Xs))
        print(f"  {kind}: params={params}  val_rmse={val_rmse:.4f}  TEST_RMSE={test_rmse:.4f}")


if __name__ == "__main__":
    main()
