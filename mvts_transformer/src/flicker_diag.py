"""
Diagnostic re-training on BenzeneConcentration fold 0 to explain the epoch-to-epoch val-loss "flicker".
Mirrors main.py's training step: same model/config as an existing k-fold run, the same fold-0
train/val split and normalisation, RAdam, batch 128, MSE on de-normalised predictions, grad-norm clip
4.0, and LADAA's attention/pool smoothness penalties. Optionally adds a cosine LR decay.
Every epoch it logs, all in eval mode:
  train / val / test RMSE with the checkpoint's running BatchNorm stats
  the same three after "precise BN" (running stats recomputed exactly over the full train set)
  relative parameter change over the epoch, and the max-over-heads pooling mass on the last timestep
Usage: python flicker_diag.py <mlp|ladaa> <LR> <const|cos> <EPOCHS> <OUT.jsonl>
"""
import glob, json, math, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn

from optimizers import get_optimizer
from ridge_refit import load_fold
from running import pool_regularizer

REF = {"mlp": "output/PLAN20261013_KFOLDSELECT_BenzeneConcentration_mlp/LR1e-3_jac0/fold0_*",
       "ladaa": "output/PLAN20261013_KFOLDSELECT_BenzeneConcentration_ladaa/LR1e-3_jac0/fold0_*"}
BS = 128


def fwd(model, X):
    o = model(X)
    return (o if isinstance(o, tuple) else (o, None, None))


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([fwd(model, X[s:s + 512])[0].reshape(-1) for s in range(0, len(X), 512)])


class precise_bn:
    """Context manager: temporarily replace BN running stats with exact full-train-set stats (the model
    caches non-leaf tensors, so it can't be deepcopied; save/restore the BN buffers in place instead)."""
    def __init__(self, model, X):
        self.model, self.X = model, X
        self.bns = [mod for mod in model.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        self.saved = [(b.momentum, {k: v.clone() for k, v in b.state_dict().items()}) for b in self.bns]
        for b in self.bns:
            b.reset_running_stats(); b.momentum = None  # cumulative average over all batches
        self.model.train()
        for mod in self.model.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
        with torch.no_grad():
            for s in range(0, len(self.X), BS):
                self.model(self.X[s:s + BS])
        return self.model

    def __exit__(self, *a):
        for b, (mom, st) in zip(self.bns, self.saved):
            b.load_state_dict(st); b.momentum = mom


def main():
    name, lr, sched, epochs, outpath = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    config, model, (Xtr, ytr), (Xva, yva), (Xte, yte) = load_fold(sorted(glob.glob(REF[name]))[-1], True)
    dev = config["device"]
    mu, sd = float(ytr.mean()), float(ytr.std())
    T = lambda a: torch.from_numpy(a).to(dev)
    Xtr, Xva, Xte, ytr, yva, yte = T(Xtr), T(Xva), T(Xte), T(ytr).float(), T(yva).float(), T(yte).float()
    opt = get_optimizer(config["optimizer"])(model.parameters(), lr=lr, weight_decay=0)
    steps = epochs * math.ceil(len(Xtr) / BS)
    lam = (lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0)))) if sched == "cos" else (lambda s: 1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    g = torch.Generator(device="cpu").manual_seed(0)
    rmse = lambda p, y: float(torch.sqrt(torch.mean((p * sd + mu - y) ** 2)))
    with open(outpath, "w") as f:
        for ep in range(epochs):
            t0 = time.time()
            w0 = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()
            model.train()
            perm = torch.randperm(len(Xtr), generator=g).to(dev)
            run_loss = 0.0
            for s in range(0, len(Xtr), BS):
                idx = perm[s:s + BS]
                pred, attn, pool = fwd(model, Xtr[idx])
                loss = ((pred.reshape(-1) * sd + mu - ytr[idx]) ** 2).mean()
                run_loss += loss.item() * len(idx)
                if config.get("smooth_attention") and config.get("reg_lambda", 0) and attn is not None:
                    A = attn.reshape(-1, attn.shape[-2], attn.shape[-1])
                    loss = loss + config["reg_lambda"] * ((A[:, :, 1:] - A[:, :, :-1]).square()).sum(dim=2).mean()
                if config.get("smooth_attention") and config.get("reg_lambda_pool", 0) and pool is not None:
                    loss = loss + config["reg_lambda_pool"] * pool_regularizer(pool, config.get("pool_reg_type", "l2smooth"))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
                opt.step(); scheduler.step()
            w1 = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
            rec = dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_running=math.sqrt(run_loss / len(Xtr)),
                       dw_rel=float((w1 - w0).norm() / w0.norm()))
            for X, y, k in ((Xtr, ytr, "train"), (Xva, yva, "val"), (Xte, yte, "test")):
                rec[k] = rmse(predict(model, X), y)
            with precise_bn(model, Xtr) as m:
                for X, y, k in ((Xtr, ytr, "train"), (Xva, yva, "val"), (Xte, yte, "test")):
                    rec["pbn_" + k] = rmse(predict(m, X), y)
            with torch.no_grad():
                model.eval(); _, _, pool = fwd(model, Xva[:256])
            rec["pool_last_max"] = float(pool[:, :, -1].mean(0).max()) if pool is not None else None
            rec["sec"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec) + "\n"); f.flush()


if __name__ == "__main__":
    main()
