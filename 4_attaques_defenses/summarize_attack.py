import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import glob, json
import numpy as np, pandas as pd

rows = []
for f in glob.glob("results/attacks/*.json"):
    d = json.load(open(f)); c = d["config"]; h = d["history"]; last = h[-5:]
    r = dict(seed=c["seed"], agg=c["agg"], attack=c["attack"])
    P = json.load(open("data/partitions.json"))[f"{c['alpha']}_{c['seed']}"]
    r["mal_share"] = len(P[c["mal"]]) / sum(len(p) for p in P)
    for m in ["auc", "f1", "recall"]:
        r[m] = np.mean([x["test"][m] for x in last])
    r["asr"] = np.mean([x["asr"]["asr"] for x in last])
    r["fnr_clean"] = np.mean([x["asr"]["fnr_clean"] for x in last])
    sel = [x["mal"] in x["sel_img"] for x in h if x["sel_img"]]      # Krum / Multi-Krum seulement
    r["mal_retenu"] = np.mean(sel) if sel else np.nan
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv("results/attacks_runs.csv", index=False)
order = ["none", "label_flip", "backdoor", "model_poison"]
g = df.groupby(["attack", "agg"])[["auc", "recall", "asr", "fnr_clean", "mal_retenu", "mal_share"]].agg(["mean", "std"]).round(3)
print(g.reindex(order, level=0).to_string())

print("\nChute d'AUC par rapport a 'none' (meme agregation, meme seed):")
for atk in order[1:]:
    for agg in sorted(df["agg"].unique()):
        a = df[(df["attack"] == atk) & (df["agg"] == agg)].set_index("seed")["auc"]
        b = df[(df["attack"] == "none") & (df["agg"] == agg)].set_index("seed")["auc"]
        d = (a - b).dropna()
        if len(d):
            print(f"{atk:12s} {agg:9s} dAUC moyen={d.mean():+.3f} | par seed: {np.round(d.values, 3)}")