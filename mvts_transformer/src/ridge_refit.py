"""
ROCKET-style readout for trained main.py k-fold runs: replace the network's trained output head with a
closed-form RidgeCV fit (alpha chosen by efficient leave-one-out / GCV on the TRAIN fold only, as in
ROCKET's RidgeCV readout), on features from the frozen best-val checkpoint.

Two feature taps (both inside model.fc, which LADAA and the per-timestep MLP share via
ClimaX.forward_pooling):
  pool   = input to model.fc    (pooled sequence representation; ridge replaces the whole 2-layer head)
  hidden = input to model.fc[-1] (post-ReLU hidden layer of the head; ridge replaces only the last Linear)
With --random, the checkpoint is NOT loaded: a freshly initialised network is used as a fixed random
feature extractor (closest analogue of ROCKET's random kernels).

Usage: python ridge_refit.py <KFOLD_OUTPUT_DIR> <CFG> [--random]
  e.g. python ridge_refit.py output/PLAN20261013_KFOLDSELECT_AppliancesEnergy_ladaa LR1e-4_jac0
Writes, for each tap, <KFOLD_OUTPUT_DIR>_ridge{tap}[rand]/<CFG>.csv (+ per-fold test_predictions.npz),
in the same format as kfold_baselines.py, so summarize_arch.py / split_ensemble.py work unchanged.
Also prints the network's own val/test RMSE recomputed here, as a sanity check against main.py's records.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from datasets.data import Normalizer, data_factory
from kfold_baselines import append_record

ALPHAS = np.logspace(-3, 5, 17)


def load_fold(run_dir, random_init):
    config = json.load(open(os.path.join(run_dir, "configuration.json")))
    config["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = json.load(open(os.path.join(run_dir, "data_indices.json")))
    data_class = data_factory[config["data_class"]]
    train_data = data_class(config["data_dir"], pattern=config["pattern"], n_proc=config["n_proc"],
                            limit_size=config["limit_size"], config=config)
    test_data = data_class(config["data_dir"], pattern="TEST", n_proc=-1, config=config)
    with open(os.path.join(run_dir, "normalization.pickle"), "rb") as f:
        normalizer = Normalizer(**pickle.load(f))  # stats from this fold's train rows (main.py:268-277)
    tr, va, te = idx["train_indices"], idx["val_indices"], idx["test_indices"]
    for data, ids in ((train_data, tr + va), (test_data, te)):
        data.feature_df.loc[ids] = normalizer.normalize(data.feature_df.loc[ids])

    if config["model"] == "climax_smooth":
        from models.ts_climax import model_factory
    elif config["model"] == "local_cnn":
        from models.local_cnn import model_factory
    else:
        raise ValueError(config["model"])
    torch.manual_seed(config["seed"])
    model = model_factory(config, train_data)
    if not random_init:
        ckpt = torch.load(os.path.join(run_dir, "checkpoints", "model_best.pth"), map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(config["device"]).eval()

    def arrays(data, ids):
        X = np.stack([data.feature_df.loc[i].values for i in ids]).astype(np.float32)  # [N, T, V]
        y = data.labels_df.loc[ids].values.ravel().astype(np.float64)
        return X, y

    return config, model, arrays(train_data, tr), arrays(train_data, va), arrays(test_data, te)


@torch.no_grad()
def features(model, X, device, bs=256):
    taps = {}
    hooks = [model.fc.register_forward_pre_hook(lambda m, a: taps.setdefault("pool", []).append(a[0].cpu())),
             model.fc[-1].register_forward_pre_hook(lambda m, a: taps.setdefault("hidden", []).append(a[0].cpu()))]
    out = []
    for s in range(0, len(X), bs):
        o = model(torch.from_numpy(X[s:s + bs]).to(device))
        out.append((o[0] if isinstance(o, tuple) else o).reshape(-1).cpu())
    for h in hooks:
        h.remove()
    return torch.cat(out).numpy(), {k: torch.cat(v).numpy().astype(np.float64) for k, v in taps.items()}


def main():
    kdir, cfg = sys.argv[1].rstrip("/"), sys.argv[2]
    random_init = "--random" in sys.argv[3:]
    runs = sorted(glob.glob(os.path.join(kdir, cfg, "fold*_*")))
    assert runs, f"no fold runs under {kdir}/{cfg}"
    suffix = "rand" if random_init else ""
    for run in runs:
        fold = os.path.basename(run).split("_")[0]
        config, model, (Xtr, ytr), (Xva, yva), (Xte, yte) = load_fold(run, random_init)
        mu, sd = ytr.mean(), ytr.std()  # main.py's --normalize_label stats (train fold only)
        nets, feats = zip(*(features(model, X, config["device"]) for X in (Xtr, Xva, Xte)))
        if not random_init:  # sanity check: network's own predictions, in label units
            ref = np.load(os.path.join(run, "predictions", "test_predictions.npz"))
            p_te = nets[2] * sd + mu if config.get("normalize_label") else nets[2]
            assert np.allclose(ref["targets"], yte), "test targets/order mismatch vs main.py"
            p_va = nets[1] * sd + mu if config.get("normalize_label") else nets[1]
            print(f"[{fold}] net: val RMSE {np.sqrt(np.mean((p_va - yva) ** 2)):.4f}  test RMSE "
                  f"{np.sqrt(np.mean((p_te - yte) ** 2)):.4f}  (main.py test RMSE "
                  f"{np.sqrt(np.mean((ref['predictions'] - yte) ** 2)):.4f})")
        for tap in ("pool", "hidden"):
            ftr, fva, fte = (f[tap] for f in feats)
            est = RidgeCV(alphas=ALPHAS)  # GCV = efficient leave-one-out on the train fold
            sc = StandardScaler().fit(ftr)
            est.fit(sc.transform(ftr), (ytr - mu) / sd)
            pva = est.predict(sc.transform(fva)) * sd + mu
            pte = est.predict(sc.transform(fte)) * sd + mu
            val_mse, test_mse = float(np.mean((pva - yva) ** 2)), float(np.mean((pte - yte) ** 2))
            out = f"{kdir}_ridge{tap}{suffix}"
            pdir = os.path.join(out, cfg, fold, "predictions")
            os.makedirs(pdir, exist_ok=True)
            np.savez(os.path.join(pdir, "test_predictions.npz"), predictions=pte, targets=yte)
            append_record(os.path.join(out, f"{cfg}.csv"), [fold, f"{cfg}_{fold}_ridge{tap}{suffix}", val_mse, test_mse])
            print(f"[{fold}] ridge-{tap}{suffix} (dim {ftr.shape[1]}, alpha {est.alpha_:.3g}): val RMSE "
                  f"{val_mse ** .5:.4f}  test RMSE {test_mse ** .5:.4f}", flush=True)


if __name__ == "__main__":
    main()
