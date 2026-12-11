import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import numpy as np, pandas as pd
df = pd.read_csv("results/summary_runs.csv")
for alpha in sorted(df["alpha"].unique()):
    base = df[(df["alpha"] == alpha) & (df["agg"] == "fedavg")].set_index("seed")
    for agg in ["fedprox", "fednova", "fedprox_nova"]:
        cur = df[(df["alpha"] == alpha) & (df["agg"] == agg)].set_index("seed")
        d = (cur["auc"] - base["auc"]).dropna()
        print(f"alpha={alpha} {agg:13s} dAUC moyen={d.mean():+.3f} | par seed: {np.round(d.values, 3)}"
              f" | > fedavg dans {(d > 0).sum()}/{len(d)} seeds")