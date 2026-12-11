import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import Data, dirichlet_partition

K, ALPHAS, SEEDS = 5, [0.1, 0.5, 1.0], [0, 1, 2, 3, 4]
data = Data(); tr = data.idx(0)
os.makedirs("results", exist_ok=True)
out = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, a in zip(axes, ALPHAS):
    for s in SEEDS:
        parts, ms = dirichlet_partition(data, tr, K, a, seed=s)
        out[f"{a}_{s}"] = parts
        if s == 0:
            print(f"\nalpha={a} seed=0 (taille min exigee: {ms})")
            n0, n1 = [], []
            for k, p in enumerate(parts):
                y = data.y_np[p]; n0.append(int((y == 0).sum())); n1.append(int((y == 1).sum()))
                print(f"  Hopital {k+1}: {len(p):5d} images | Normal={n0[-1]:4d} Pneumonie={n1[-1]:4d}"
                      f" | %pneumonie={100*n1[-1]/len(p):.0f}")
            x = np.arange(K)
            ax.bar(x, n0, label="Normal"); ax.bar(x, n1, bottom=n0, label="Pneumonie")
            ax.set_title(f"Dirichlet alpha={a}"); ax.set_xticks(x)
            ax.set_xticklabels([f"H{k+1}" for k in x]); ax.set_ylabel("Images")
axes[0].legend()
plt.tight_layout(); plt.savefig("results/partitions.png", dpi=150)
json.dump(out, open("data/partitions.json", "w"))
print("\nSauvegarde: data/partitions.json, results/partitions.png")