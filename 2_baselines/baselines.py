import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from common import Data, Central, DEV, set_seed, metrics

data = Data()
tr, va, te = data.idx(0), data.idx(1), data.idx(2)

@torch.no_grad()
def predict(model, ix, bs=256):
    model.eval(); ps = []
    for i in range(0, len(ix), bs):
        xi, xm, _ = data.batch(ix[i:i+bs])
        ps.append(torch.sigmoid(model(xi, xm)).cpu().numpy())
    return np.concatenate(ps)

def run(kind, seed, epochs=20, bs=64, lr=1e-3):
    set_seed(seed)
    model = Central(kind, data.meta_dim).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_f1, best = -1, None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            xi, xm, yb = data.batch(perm[i:i+bs])
            loss = F.binary_cross_entropy_with_logits(model(xi, xm), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        mv = metrics(data.y_np[va], predict(model, va))
        if mv["f1"] > best_f1:                      # selection sur la validation
            best_f1 = mv["f1"]
            best = dict(epoch=ep + 1, val_f1=mv["f1"],
                        **{"test_" + k: v for k, v in metrics(data.y_np[te], predict(model, te)).items()})
    return best

rows = []
for kind in ["image", "meta", "multi"]:
    for seed in [0, 1, 2]:
        r = run(kind, seed); r.update(kind=kind, seed=seed); rows.append(r)
        print(f"{kind:6s} seed={seed} epoch={r['epoch']:2d} | val F1={r['val_f1']:.3f} | "
              f"test F1={r['test_f1']:.3f} rappel={r['test_recall']:.3f} AUC={r['test_auc']:.3f}")
df = pd.DataFrame(rows); df.to_csv("results/baselines.csv", index=False)
cols = ["test_acc", "test_precision", "test_recall", "test_f1", "test_auc"]
print("\nMoyenne +- ecart-type sur 3 seeds (test):")
print(df.groupby("kind")[cols].agg(["mean", "std"]).round(3).T)