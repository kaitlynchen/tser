"""
Scratch script (one-off analysis, not a reusable pipeline): "last-timestep-only nowcast" baseline
for BenzeneConcentration, to directly test the theory that the true function is near-deterministic
given just the raw sensor reading(s) at the final timestep (index T-1), vs needing genuine
cross-timestep mixing (as tsfresh's "joint" feature importance mass would suggest).

Protocol matches tsfresh_baseline.py / rocket_inception_baseline.py exactly for comparability:
  - Load BenzeneConcentration TRAIN/TEST via datasets.utils.load_from_tsfile_to_dataframe +
    interpolate_missing.
  - Val = last 20% of TRAIN in original file order (sequential split convention for this dataset).
  - Sweep MLPRegressor / HistGradientBoostingRegressor / XGBRegressor hyperparameters, select by
    val RMSE, refit best config on train+val, evaluate once on held-out TEST.
  - Primary: last-1-timestep (8-dim vector: one raw reading per channel).
  - Secondary/robustness: last-K timesteps flattened, K in {1,2,3,5,10}.

Usage: python scratch_last_timestep_baseline.py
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

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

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
    """df: (n_samples, n_dims) dataframe of pd.Series -> (n_samples, n_dims, T) ndarray."""
    n_samples, n_dims = df.shape
    T = len(df.iloc[0, 0])
    out = np.empty((n_samples, n_dims, T), dtype=np.float64)
    for i in range(n_samples):
        for d in range(n_dims):
            out[i, d, :] = df.iloc[i, d].to_numpy()
    return out


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)


def last_k_features(arr3d, k):
    """arr3d: (n, n_dims, T) -> (n, n_dims*k) flattened last-k-timesteps feature vector,
    ordered dim-major then time (channel 0 @ t=T-k..T-1, channel 1 @ t=T-k..T-1, ...)."""
    n, n_dims, T = arr3d.shape
    last_k = arr3d[:, :, T - k:T]  # (n, n_dims, k)
    return last_k.reshape(n, n_dims * k)


def sweep_and_eval(fit_X, fit_y, val_X, val_y, combined_X, combined_y, test_X, test_y, tag):
    scaler = StandardScaler().fit(fit_X)
    fit_Xs, val_Xs = scaler.transform(fit_X), scaler.transform(val_X)

    results = []

    # MLPRegressor sweep
    for hidden in [(8,), (16,), (32,), (16, 16), (32, 16), (64, 32)]:
        for alpha in [1e-4, 1e-3, 1e-2, 1e-1]:
            model = MLPRegressor(
                hidden_layer_sizes=hidden, alpha=alpha, max_iter=3000,
                early_stopping=True, random_state=0,
            )
            try:
                model.fit(fit_Xs, fit_y)
                v_rmse = rmse(val_y, model.predict(val_Xs))
            except Exception:
                continue
            results.append(("mlp", {"hidden": hidden, "alpha": alpha}, v_rmse))

    # HistGradientBoostingRegressor sweep
    for max_depth in [2, 3, 5, None]:
        for max_iter in [100, 300]:
            for lr in [0.05, 0.1]:
                model = HistGradientBoostingRegressor(
                    max_depth=max_depth, max_iter=max_iter, learning_rate=lr, random_state=0
                )
                model.fit(fit_Xs, fit_y)
                v_rmse = rmse(val_y, model.predict(val_Xs))
                results.append(("hgb", {"max_depth": max_depth, "max_iter": max_iter, "lr": lr}, v_rmse))

    # XGBRegressor sweep (if available)
    if HAS_XGB:
        for max_depth in [2, 3, 5]:
            for n_estimators in [100, 300]:
                for lr in [0.05, 0.1]:
                    model = XGBRegressor(
                        max_depth=max_depth, n_estimators=n_estimators, learning_rate=lr,
                        random_state=0, verbosity=0,
                    )
                    model.fit(fit_Xs, fit_y)
                    v_rmse = rmse(val_y, model.predict(val_Xs))
                    results.append(("xgb", {"max_depth": max_depth, "n_estimators": n_estimators, "lr": lr}, v_rmse))

    results.sort(key=lambda r: r[2])
    print(f"\n[{tag}] val RMSE leaderboard (top 5):")
    for kind, params, v_rmse in results[:5]:
        print(f"  {kind} {params}: val_rmse={v_rmse:.4f}")

    best_kind, best_params, best_val_rmse = results[0]

    combined_Xs = scaler.fit_transform(combined_X)  # refit scaler on train+val for final fit
    test_Xs = scaler.transform(test_X)

    if best_kind == "mlp":
        final_model = MLPRegressor(
            hidden_layer_sizes=best_params["hidden"], alpha=best_params["alpha"],
            max_iter=3000, early_stopping=True, random_state=0,
        )
    elif best_kind == "hgb":
        final_model = HistGradientBoostingRegressor(
            max_depth=best_params["max_depth"], max_iter=best_params["max_iter"],
            learning_rate=best_params["lr"], random_state=0,
        )
    else:
        final_model = XGBRegressor(
            max_depth=best_params["max_depth"], n_estimators=best_params["n_estimators"],
            learning_rate=best_params["lr"], random_state=0, verbosity=0,
        )
    final_model.fit(combined_Xs, combined_y)
    test_pred = final_model.predict(test_Xs)
    test_rmse = rmse(test_y, test_pred)

    print(f"[{tag}] SELECTED: {best_kind} {best_params} | val_rmse={best_val_rmse:.4f} | TEST RMSE={test_rmse:.4f}")
    return test_rmse, best_kind, best_params, best_val_rmse


def main():
    t0 = time.time()
    train_df, train_y = load_split("TRAIN")
    test_df, test_y = load_split("TEST")
    print(f"[{DATASET}] loaded TRAIN n={len(train_y)}, TEST n={len(test_y)} ({time.time()-t0:.1f}s)")

    n_train = len(train_y)
    cutoff = int(n_train * 0.8)
    fit_y, val_y = train_y[:cutoff], train_y[cutoff:]
    print(f"[{DATASET}] fit n={len(fit_y)}, val n={len(val_y)}")

    train_arr = to_3d_array(train_df)  # (n_train, n_dims, T)
    test_arr = to_3d_array(test_df)
    n_dims, T = train_arr.shape[1], train_arr.shape[2]
    print(f"[{DATASET}] n_dims={n_dims}, T={T}")

    fit_arr, val_arr = train_arr[:cutoff], train_arr[cutoff:]
    combined_arr = train_arr  # fit+val combined is just the full TRAIN array

    summary = {}
    for k in [1, 2, 3, 5, 10]:
        fit_X = last_k_features(fit_arr, k)
        val_X = last_k_features(val_arr, k)
        combined_X = last_k_features(combined_arr, k)
        test_X = last_k_features(test_arr, k)
        tag = f"last_{k}_timesteps"
        test_rmse, best_kind, best_params, best_val_rmse = sweep_and_eval(
            fit_X, fit_y, val_X, val_y, combined_X, train_y, test_X, test_y, tag
        )
        summary[k] = (test_rmse, best_kind, best_params, best_val_rmse)

    print(f"\n[{DATASET}] ===== SUMMARY (last-K-timesteps-only baselines) =====")
    for k in [1, 2, 3, 5, 10]:
        test_rmse, best_kind, best_params, best_val_rmse = summary[k]
        print(f"  K={k:2d}: TEST RMSE={test_rmse:.4f}  (best={best_kind} {best_params}, val_rmse={best_val_rmse:.4f})")


if __name__ == "__main__":
    main()
