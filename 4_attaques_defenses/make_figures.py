import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/attacks_runs.csv")
df["trigger_gain"] = df["asr"] - df["fnr_clean"]
aggs = ["fedavg", "fedprox", "krum", "multikrum", "median", "clip", "clipnoise"]
attacks = ["none", "label_flip", "backdoor", "model_poison"]

def fmt(s): return f"{s.mean():.3f} ± {s.std():.3f}"
rows = []
for atk in attacks:
    for agg in aggs:
        s = df[(df["attack"] == atk) & (df["agg"] == agg)]
        rows.append(dict(attaque=atk, methode=agg, AUC=fmt(s["auc"]),
                         rappel=fmt(s["recall"]), gain_trigger=fmt(s["trigger_gain"]),
                         n_seeds=len(s)))
tab = pd.DataFrame(rows)
print(tab.to_string(index=False)); tab.to_csv("results/attacks_report_table.csv", index=False)

print("\nPart de donnees de l'hopital malveillant par seed:")
print(df.groupby("seed")["mal_share"].first().round(3).to_string())

print("\nMethode vs FedAvg sous la MEME attaque (AUC, meme seed):")
for atk in attacks[1:]:
    base = df[(df["attack"] == atk) & (df["agg"] == "fedavg")].set_index("seed")["auc"]
    for agg in aggs[1:]:
        cur = df[(df["attack"] == atk) & (df["agg"] == agg)].set_index("seed")["auc"]
        d = (cur - base).dropna()
        print(f"{atk:12s} {agg:9s} dAUC moyen={d.mean():+.3f} | > fedavg dans {(d > 0).sum()}/{len(d)} seeds")

print("\nClip vs Krum / Mediane sous model_poison (AUC, meme seed):")
cl = df[(df["attack"] == "model_poison") & (df["agg"] == "clip")].set_index("seed")["auc"]
for other in ["krum", "median"]:
    o = df[(df["attack"] == "model_poison") & (df["agg"] == other)].set_index("seed")["auc"]
    d = (cl - o).dropna()
    print(f"clip - {other:7s} dAUC moyen={d.mean():+.3f} | clip meilleur dans {(d > 0).sum()}/{len(d)} seeds")

def barplot(metric, title, fname, atks, ylabel):
    fig, ax = plt.subplots(figsize=(12, 4.5)); w = 0.11
    for j, agg in enumerate(aggs):
        for i, atk in enumerate(atks):
            v = df[(df["agg"] == agg) & (df["attack"] == atk)][metric].values
            x = i + (j - (len(aggs) - 1) / 2) * w
            ax.bar(x, v.mean(), w, color=f"C{j}", label=agg if i == 0 else None, alpha=.75)
    ax.set_xticks(range(len(atks))); ax.set_xticklabels(atks)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=8, ncol=7)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()

barplot("auc", "AUC test par attaque et agregation",
        "results/fig_attacks_auc.png", attacks, "AUC test")
barplot("recall", "Rappel (sensibilite) par attaque et agregation",
        "results/fig_attacks_recall.png", attacks, "rappel test")
barplot("trigger_gain", "Backdoor: gain du trigger (ASR - FNR sans trigger)",
        "results/fig_backdoor_gain.png", ["backdoor"], "gain du trigger")
print("\nFigures: fig_attacks_auc.png, fig_attacks_recall.png, fig_backdoor_gain.png")