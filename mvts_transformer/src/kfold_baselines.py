"""
ROCKET / InceptionTime / XGBoost under the same 5-fold CV protocol as main.py --cv_num_folds 5
(see repro_scripts/plan_20261013/kfold_select.sh).

Folds are not re-derived: each fold's train/val IDs are read from the data_indices.json of an existing
main.py k-fold run on the same dataset (IDs are row positions in <DATASET>_TRAIN.ts), so the splits are
identical to the MLP/LADAA/TST runs. Each fold model is fit on that fold's train rows only, evaluated
on its val rows (for hyperparameter selection) and on the full, fixed TEST file. Outputs mirror
main.py so summarize_arch.py and split_ensemble.py work unchanged:
    <OUT>/<CFG>.csv                                       one row per fold (Best loss = val MSE, Test loss = test MSE)
    <OUT>/<CFG>/fold<k>/predictions/test_predictions.npz  for split_ensemble.py

Envs: rocket/inception need `tser_tsc` (aeon); xgboost needs `tser`.
Usage: python kfold_baselines.py <DATASET> <rocket|inception|xgboost> <CFG> [FOLD ...]
"""
import fcntl
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

from datasets import utils
from datasets.data import interpolate_missing

warnings.filterwarnings("ignore")

DATA_ROOT = "/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER"
NUM_FOLDS = 5
N_CPUS = len(os.sched_getaffinity(0))  # n_jobs=-1 over-asks numba on cgroup-limited nodes
# Any completed main.py k-fold config works; folds don't depend on model/LR.
REF_RUNS = "output/PLAN20261013_KFOLDSELECT_{data}_mlp/LR1e-3_jac0/fold{k}_*"

CONFIGS = {
    "rocket": {
        "norm1": dict(normalise=True),   # aeon's RocketRegressor default: per-series z-normalisation
        "norm0": dict(normalise=False),  # keeps absolute level (inputs still channel-standardised)
    },
    "inception": {
        "ep200": dict(n_epochs=200),
        "ep600": dict(n_epochs=600),
    },
    "xgboost": {
        f"d{d}_lr{lr}": dict(max_depth=d, learning_rate=lr)
        for d in (4, 8, 12) for lr in (0.03, 0.1)
    },
}


def load_split(dataset, split):
    df, y = utils.load_from_tsfile_to_dataframe(
        f"{DATA_ROOT}/{dataset}/{dataset}_{split}.ts", return_separate_X_and_y=True, replace_missing_vals_with="NaN"
    )
    df = df.applymap(interpolate_missing)
    X = np.stack([np.stack([df.iloc[i, c].to_numpy(dtype=np.float64) for c in range(df.shape[1])])
                  for i in range(len(df))])  # [N, C, T]
    return X, np.asarray(y, dtype=np.float64)


def fold_indices(dataset, k):
    runs = sorted(glob.glob(REF_RUNS.format(data=dataset, k=k)))
    assert runs, f"no reference main.py run for {dataset} fold {k}"
    idx = [json.load(open(os.path.join(r, "data_indices.json"))) for r in runs]
    assert all(i["val_indices"] == idx[0]["val_indices"] for i in idx), f"reference runs disagree on fold {k}"
    tr, va = np.array(idx[0]["train_indices"]), np.array(idx[0]["val_indices"])
    assert not set(tr) & set(va)
    return tr, va


def standardise(X_fit, *others):
    mu = np.nanmean(X_fit, axis=(0, 2), keepdims=True)
    sd = np.nanstd(X_fit, axis=(0, 2), keepdims=True) + 1e-8
    return [np.nan_to_num((x - mu) / sd) for x in (X_fit,) + others]


def fit_predict(model, params, X_fit, y_fit, X_val, y_val, X_test, workdir):
    if model == "rocket":
        from aeon.transformations.collection.convolution_based import Rocket
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        # Same pipeline as aeon's RocketRegressor, which hard-codes Rocket(normalise=True).
        est = make_pipeline(Rocket(n_kernels=10000, normalise=params["normalise"], n_jobs=N_CPUS, random_state=0),
                            StandardScaler(with_mean=False), RidgeCV(alphas=np.logspace(-3, 3, 10)))
        est.fit(X_fit, y_fit)
        return est.predict(X_val), est.predict(X_test)
    if model == "inception":
        from aeon.regression.deep_learning import InceptionTimeRegressor
        # One network per fold, so "single-run" means one model, as for MLP/LADAA; the 5-fold ensemble
        # plays the role of InceptionTime's usual 5-network ensemble. Labels standardised on train rows.
        y_mu, y_sd = y_fit.mean(), y_fit.std() + 1e-8
        est = InceptionTimeRegressor(n_regressors=1, n_epochs=params["n_epochs"], batch_size=64,
                                     random_state=0, file_path=workdir + "/", verbose=False)
        est.fit(X_fit, (y_fit - y_mu) / y_sd)
        return est.predict(X_val) * y_sd + y_mu, est.predict(X_test) * y_sd + y_mu
    if model == "xgboost":
        from xgboost import XGBRegressor
        # Flattened [C*T] features, as in Tan et al.; early stopping on the val fold mirrors main.py's
        # val-based checkpoint selection.
        flat = lambda X: X.reshape(len(X), -1)
        est = XGBRegressor(n_estimators=2000, early_stopping_rounds=100, tree_method="hist",
                           n_jobs=N_CPUS, random_state=0, **params)
        est.fit(flat(X_fit), y_fit, eval_set=[(flat(X_val), y_val)], verbose=False)
        return est.predict(flat(X_val)), est.predict(flat(X_test))
    raise ValueError(model)


def append_record(path, row):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if f.tell() == 0:
            f.write("Timestamp,Name,Best loss,Test loss\n")
        f.write(",".join(str(v) for v in row) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def main():
    dataset, model, cfg = sys.argv[1:4]
    folds = [int(f) for f in sys.argv[4:]] or list(range(NUM_FOLDS))
    params = CONFIGS[model][cfg]
    out = f"./output/PLAN20261013_KFOLDSELECT_{dataset}_{model}"

    X_train, y_train = load_split(dataset, "TRAIN")
    X_test, y_test = load_split(dataset, "TEST")
    for k in folds:
        t0 = time.time()
        tr, va = fold_indices(dataset, k)
        X_fit, X_val, X_te = standardise(X_train[tr], X_train[va], X_test)
        workdir = os.path.join(out, cfg, f"fold{k}")
        os.makedirs(os.path.join(workdir, "predictions"), exist_ok=True)
        val_pred, test_pred = fit_predict(model, params, X_fit, y_train[tr], X_val, y_train[va], X_te, workdir)
        val_mse = float(np.mean((np.ravel(val_pred) - y_train[va]) ** 2))
        test_mse = float(np.mean((np.ravel(test_pred) - y_test) ** 2))
        np.savez(os.path.join(workdir, "predictions", "test_predictions.npz"),
                 predictions=np.ravel(test_pred), targets=y_test)  # 1-D, same as main.py's
        append_record(os.path.join(out, f"{cfg}.csv"), [f"fold{k}", f"{model}_{cfg}_fold{k}", val_mse, test_mse])
        print(f"[{dataset} {model} {cfg} fold{k}] val RMSE {val_mse ** .5:.4f}  test RMSE {test_mse ** .5:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
