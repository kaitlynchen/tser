"""Summarize an arch_sweep output dir: per config, mean±std over seeds of val/test RMSE (loss columns are MSE)."""
import glob, os, sys
import numpy as np
import pandas as pd

rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.xls")) + glob.glob(os.path.join(sys.argv[1], "*.csv"))):
    df = pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f, engine="xlrd")
    df = df[~df["Timestamp"].isin(["MEAN", "STD"])]
    v = np.sqrt(pd.to_numeric(df["Best loss"], errors="coerce").dropna().to_numpy())
    t = np.sqrt(pd.to_numeric(df["Test loss"], errors="coerce").dropna().to_numpy())
    sd = lambda a: a.std(ddof=1) if len(a) > 1 else float("nan")
    rows.append(dict(config=os.path.basename(f)[:-4], n=len(t), val=v.mean(), val_sd=sd(v), test=t.mean(), test_sd=sd(t)))
out = pd.DataFrame(rows).sort_values("val")
pd.set_option("display.width", 200, "display.max_rows", 500)
print(out.round(3).to_string(index=False))
print("\nval-selected config:", out.iloc[0]["config"], "-> test", round(out.iloc[0]["test"], 3),
      "| best test overall:", out.sort_values("test").iloc[0]["config"], round(out["test"].min(), 3))
