"""
Scratch script (one-off analysis): Lasso sparse feature selection on cached tsfresh features for
BenzeneConcentration, for interpretability/intuition alongside the permutation-importance analysis
in tsfresh_importance.py. Lasso's L1 penalty gives a genuinely sparse selected set (unlike Ridge or
HGB's permutation importance over all 5735 features), so we can read off literally which handful of
tsfresh features the model leans on, and check whether they look "recency-flavored" (last value /
last-location-of-max / low-lag autocorrelation / short-suffix-window stats) -- consistent with the
last-timestep-nowcast theory -- or something else.

Requires tsfresh_baseline.py to have already been run for BenzeneConcentration (caches raw/unscaled
fit/val/test feature matrices to ./tsfresh_cache/BenzeneConcentration.pkl).

Usage: python scratch_lasso_tsfresh.py
"""
import pickle
import warnings

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CACHE_DIR = "./tsfresh_cache"
DATASET = "BenzeneConcentration"


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)


def main():
    with open(f"{CACHE_DIR}/{DATASET}.pkl", "rb") as f:
        cache = pickle.load(f)

    feature_names = np.asarray(cache["feature_names"])
    fit_X, val_X, test_X = cache["fit_X"], cache["val_X"], cache["test_X"]
    fit_y, val_y, test_y = cache["fit_y"], cache["val_y"], cache["test_y"]
    print(f"[{DATASET}] fit={fit_X.shape}, val={val_X.shape}, test={test_X.shape}")

    scaler = StandardScaler().fit(fit_X)
    fit_Xs, val_Xs, test_Xs = scaler.transform(fit_X), scaler.transform(val_X), scaler.transform(test_X)

    alphas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    results = []
    for alpha in alphas:
        model = Lasso(alpha=alpha, max_iter=20000, random_state=0)
        model.fit(fit_Xs, fit_y)
        v_rmse = rmse(val_y, model.predict(val_Xs))
        n_nonzero = int(np.sum(model.coef_ != 0))
        results.append((alpha, v_rmse, n_nonzero))
        print(f"  alpha={alpha:8.4f}  val_rmse={v_rmse:.4f}  n_nonzero={n_nonzero}")

    results.sort(key=lambda r: r[1])
    best_alpha, best_val_rmse, best_n_nonzero = results[0]
    print(f"\n[{DATASET}] best alpha={best_alpha} (val_rmse={best_val_rmse:.4f}, n_nonzero={best_n_nonzero})")

    # Refit on train+val combined (scaler refit on combined, matching tsfresh_baseline.py convention),
    # evaluate once on held-out TEST.
    combined_X = np.concatenate([fit_X, val_X], axis=0)
    combined_y = np.concatenate([fit_y, val_y], axis=0)
    combined_scaler = StandardScaler().fit(combined_X)
    combined_Xs = combined_scaler.transform(combined_X)
    test_Xs_final = combined_scaler.transform(test_X)

    final_model = Lasso(alpha=best_alpha, max_iter=20000, random_state=0)
    final_model.fit(combined_Xs, combined_y)
    test_pred = final_model.predict(test_Xs_final)
    test_rmse = rmse(test_y, test_pred)
    n_nonzero_final = int(np.sum(final_model.coef_ != 0))
    print(f"[{DATASET}] SELECTED Lasso alpha={best_alpha} | val_rmse={best_val_rmse:.4f} | "
          f"TEST RMSE={test_rmse:.4f} | n_nonzero (train+val fit)={n_nonzero_final}")

    # Report sparse coefficients (standardized scale) sorted by |coef|, from the train+val-fit model
    # (the one actually used for the TEST number above).
    coefs = final_model.coef_
    nonzero_idx = np.where(coefs != 0)[0]
    order = nonzero_idx[np.argsort(-np.abs(coefs[nonzero_idx]))]

    print(f"\n[{DATASET}] top {min(20, len(order))} nonzero Lasso coefficients (standardized scale), "
          f"out of {len(order)} total nonzero:")
    for i in order[:20]:
        print(f"  {coefs[i]:+.4f}  {feature_names[i]}")

    # Also flag recency-related features among ALL nonzero coefficients (not just top 20)
    recency_keywords = ["last_location", "first_location", "time_reversal_asymmetry",
                         "autocorrelation", "mean_change", "mean_abs_change", "c3",
                         "linear_trend", "longest_strike"]
    print(f"\n[{DATASET}] recency/derivative-flavored features among all {len(order)} nonzero coefs:")
    any_flagged = False
    for i in order:
        name = feature_names[i]
        if any(kw in name for kw in recency_keywords):
            print(f"  {coefs[i]:+.4f}  {name}")
            any_flagged = True
    if not any_flagged:
        print("  (none)")


if __name__ == "__main__":
    main()
