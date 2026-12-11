import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import argparse, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/runs_grid")
ap.add_argument("--out", default="results/summary")
a = ap.parse_args()

rows, curves = [], {}
for f in glob.glob(f"{a.dir}/**/*.json", recursive=True):
    d = json.load(open(f)); c = d["config"]; h = d["history"]; last = h[-5:]
    r = dict(alpha=c["alpha"], agg=c["agg"], mu=c["mu"], seed=c["seed"])
    for m in ["auc", "f1", "recall", "precision", "acc"]:
        r[m] = np.mean([x["test"][m] for x in last])
    r["auc_best_val"] = max(x["test"]["auc"] for x in h)
    r["rounds_to_0.90"] = next((x["round"] for x in h if x["test"]["auc"] >= 0.90), len(h) + 1)
    rows.append(r)
    curves.setdefault((c["alpha"], c["agg"], c["mu"]), []).append([x["test"]["auc"] for x in h])

df = pd.DataFrame(rows)
g = df.groupby(["alpha", "agg", "mu"])[["auc", "f1", "recall", "precision", "rounds_to_0.90"]].agg(["mean", "std"]).round(3)
print(g.to_string()); df.to_csv(a.out + "_runs.csv", index=False); g.to_csv(a.out + "_table.csv")

alphas = sorted({k[0] for k in curves})
fig, axes = plt.subplots(1, len(alphas), figsize=(5 * len(alphas), 4), squeeze=False)
for ax, al in zip(axes[0], alphas):
    for (alpha, agg, mu), cs in sorted(curves.items()):
        if alpha == al:
            ax.plot(np.mean(cs, 0), label=f"{agg} (mu={mu})")
    ax.set_title(f"alpha={al}"); ax.set_xlabel("round"); ax.set_ylabel("AUC test"); ax.grid(alpha=.3)
axes[0][0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(a.out + "_convergence.png", dpi=150)