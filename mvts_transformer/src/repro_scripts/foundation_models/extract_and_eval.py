"""
Evaluates pretrained time-series foundation models on TSER datasets via the standard "frozen
embeddings + trained head" protocol used in their own papers (MOMENT: frozen encoder + SVM/linear
probe for classification; Chronos embeddings: frozen encoder + linear head, as in the ARTEMIS paper's
use of Chronos-2 features for regression). Neither model's own paper evaluated TSER directly, so this
swaps the classification head for a regressor (Ridge + a small MLP), keeping the rest of the protocol
(frozen backbone, no fine-tuning, same style of lightweight head) the same.

Two separate conda envs are needed (incompatible transformers/torch pins): `tsfm` (chronos-forecasting)
and `tsfm_moment` (momentfm). Run this script once per (model, dataset) from the matching env, e.g.:
    conda activate tsfm        && python extract_and_eval.py --model chronos --dataset AppliancesEnergy
    conda activate tsfm_moment && python extract_and_eval.py --model moment  --dataset AppliancesEnergy

Embedding protocol (both models are fundamentally univariate/short-context; TSER datasets are
multivariate):
  - Chronos (ChronosPipeline.embed, see amazon-science/chronos-forecasting): embeds each CHANNEL of
    each series independently (the model has no native multivariate mode), mean-pools over the
    token/time axis of the returned encoder embeddings, then mean-pools over channels to get one
    fixed-size vector per example.
  - MOMENT (MOMENTPipeline, task_name="embedding"): natively accepts [batch, n_channels,
    context_length] and returns one pooled [batch, d_model] embedding per example already handling
    multivariate input internally (channel-independent patching + pooling in the backbone). Series are
    padded/truncated to MOMENT's native context length (512) with an input_mask marking real timesteps.

Missing values (several TSER datasets have @missing true) are handled with per-channel linear
interpolation (pandas), then forward/backward-fill for leading/trailing NaNs, then 0-fill for any
channel that is entirely missing in a given series.

Head protocol: embeddings are standardized (fit on train only), then a Ridge regressor and a small
MLPRegressor are each tuned by sweeping a few hyperparameter values and selecting via a held-out
validation split (last 20% of TRAIN, sequential -- same convention as the rest of this project's honest
baselines), then refit on the full TRAIN split and evaluated on the untouched TEST split. RMSE is
reported on the RAW (non-normalized) label scale, matching how "Test loss" is reported elsewhere in
this project (see running.py: predictions are un-normalized via label_mean/label_std before the loss
that gets logged).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from aeon.datasets import load_from_ts_file
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DATA_ROOT = "/mnt/beegfs/bulk/mirror/jyf6/datasets/TSER"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_dataset(name):
    root = os.path.join(DATA_ROOT, name)
    X_train, y_train = load_from_ts_file(os.path.join(root, f"{name}_TRAIN.ts"))
    X_test, y_test = load_from_ts_file(os.path.join(root, f"{name}_TEST.ts"))
    X_train = impute_missing(X_train.astype(np.float32))
    X_test = impute_missing(X_test.astype(np.float32))
    return X_train, y_train.astype(np.float64), X_test, y_test.astype(np.float64)


def impute_missing(X):
    """X: [N, C, T]. Per-(example, channel) linear interpolation, then ffill/bfill, then 0-fill."""
    N, C, T = X.shape
    out = X.copy()
    for n in range(N):
        for c in range(C):
            s = pd.Series(out[n, c])
            if s.isna().all():
                out[n, c] = 0.0
                continue
            s = s.interpolate(limit_direction="both")
            out[n, c] = s.to_numpy()
    out = np.nan_to_num(out, nan=0.0)
    return out


def embed_chronos(X, batch_size=512, model_id="amazon/chronos-t5-base"):
    import torch
    from chronos import ChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = ChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=torch.float32)

    N, C, T = X.shape
    flat = X.reshape(N * C, T)
    pooled = []
    for i in range(0, flat.shape[0], batch_size):
        chunk = torch.tensor(flat[i : i + batch_size], dtype=torch.float32)
        emb, _ = pipeline.embed(chunk)  # [b, L, D] (L = T or T+1 with EOS)
        pooled.append(emb.mean(dim=1).float().cpu().numpy())
    pooled = np.concatenate(pooled, axis=0)  # [N*C, D]
    pooled = pooled.reshape(N, C, -1).mean(axis=1)  # mean over channels -> [N, D]
    return pooled


def embed_moment(X, batch_size=64, model_id="AutonLab/MOMENT-1-large", seq_len=512):
    import torch
    from momentfm import MOMENTPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MOMENTPipeline.from_pretrained(model_id, model_kwargs={"task_name": "embedding"})
    model.init()
    model = model.to(device).float().eval()

    N, C, T = X.shape
    if T > seq_len:
        X = X[:, :, :seq_len]
        T = seq_len
    pad = seq_len - T
    mask = np.ones((N, seq_len), dtype=np.float32)
    if pad > 0:
        X = np.pad(X, ((0, 0), (0, 0), (0, pad)), mode="constant")
        mask[:, T:] = 0.0

    embs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            x = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
            m = torch.tensor(mask[i : i + batch_size], dtype=torch.float32, device=device)
            out = model(x_enc=x, input_mask=m)
            embs.append(out.embeddings.float().cpu().numpy())
    return np.concatenate(embs, axis=0)  # [N, D]


def fit_and_eval_heads(train_emb, train_y, test_emb, test_y, val_frac=0.2):
    scaler = StandardScaler().fit(train_emb)
    train_emb = scaler.transform(train_emb)
    test_emb = scaler.transform(test_emb)

    n_val = max(1, int(len(train_emb) * val_frac))
    tr_emb, val_emb = train_emb[:-n_val], train_emb[-n_val:]
    tr_y, val_y = train_y[:-n_val], train_y[-n_val:]

    def rmse(pred, y):
        return float(np.sqrt(np.mean((pred - y) ** 2)))

    results = {}

    best_alpha, best_val = None, np.inf
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
        val_rmse = rmse(Ridge(alpha=alpha).fit(tr_emb, tr_y).predict(val_emb), val_y)
        if val_rmse < best_val:
            best_val, best_alpha = val_rmse, alpha
    final = Ridge(alpha=best_alpha).fit(train_emb, train_y)
    results["ridge"] = dict(alpha=best_alpha, val_rmse=best_val, test_rmse=rmse(final.predict(test_emb), test_y))

    best_hidden, best_val_mlp = None, np.inf
    for hidden in [(32,), (64,), (128,)]:
        mlp = MLPRegressor(hidden_layer_sizes=hidden, max_iter=3000, random_state=0,
                            early_stopping=True, alpha=1e-2).fit(tr_emb, tr_y)
        val_rmse = rmse(mlp.predict(val_emb), val_y)
        if val_rmse < best_val_mlp:
            best_val_mlp, best_hidden = val_rmse, hidden
    final_mlp = MLPRegressor(hidden_layer_sizes=best_hidden, max_iter=3000, random_state=0,
                              early_stopping=True, alpha=1e-2).fit(train_emb, train_y)
    results["mlp"] = dict(hidden=best_hidden, val_rmse=best_val_mlp, test_rmse=rmse(final_mlp.predict(test_emb), test_y))

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["chronos", "moment"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model_id", default=None)
    args = parser.parse_args()

    print(f"Loading {args.dataset} ...", flush=True)
    X_train, y_train, X_test, y_test = load_dataset(args.dataset)
    print(f"  train {X_train.shape}, test {X_test.shape}", flush=True)

    t0 = time.time()
    if args.model == "chronos":
        model_id = args.model_id or "amazon/chronos-t5-base"
        train_emb = embed_chronos(X_train, model_id=model_id)
        test_emb = embed_chronos(X_test, model_id=model_id)
    else:
        model_id = args.model_id or "AutonLab/MOMENT-1-large"
        train_emb = embed_moment(X_train, model_id=model_id)
        test_emb = embed_moment(X_test, model_id=model_id)
    embed_time = time.time() - t0
    print(f"  embeddings: train {train_emb.shape}, test {test_emb.shape} ({embed_time:.1f}s)", flush=True)

    results = fit_and_eval_heads(train_emb, y_train, test_emb, y_test)
    results["model"] = args.model
    results["model_id"] = model_id
    results["dataset"] = args.dataset
    results["embed_seconds"] = embed_time
    print(json.dumps(results, indent=2), flush=True)

    out_path = os.path.join(RESULTS_DIR, f"{args.model}_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
