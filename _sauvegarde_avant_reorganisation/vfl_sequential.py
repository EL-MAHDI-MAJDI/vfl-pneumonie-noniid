import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from common import Data, ImgEnc, MetaEnc, TopModel, DEV, set_seed, metrics

EMB = 32
PROX = ("fedprox", "fedprox_nova")

def get_w(m): return [p.detach().clone() for p in m.parameters()]

def set_w(m, w):
    with torch.no_grad():
        for p, t in zip(m.parameters(), w): p.copy_(t)

def aggregate(w_g, deltas, taus, ns, agg, lr, mu):
    """w_g: poids globaux; deltas[k]: w_k - w_g; taus[k]: nb de pas locaux; ns[k]: taille."""
    N = float(sum(ns)); p = [n / N for n in ns]
    if agg in ("fedavg", "fedprox"):
        return [w_g[j] + sum(pk * dk[j] for pk, dk in zip(p, deltas)) for j in range(len(w_g))]
    # FedNova (et variante avec solveur proximal)
    if mu > 0:
        a = [(1 - (1 - lr * mu) ** t) / (lr * mu) for t in taus]   # pas effectifs
    else:
        a = [float(t) for t in taus]
    a_eff = sum(pk * ak for pk, ak in zip(p, a))
    return [w_g[j] + a_eff * sum(pk * dk[j] / ak for pk, dk, ak in zip(p, deltas, a))
            for j in range(len(w_g))]

@torch.no_grad()
def evaluate(data, img, meta, top, ix, bs=256):
    img.eval(); meta.eval(); top.eval(); ps = []
    for i in range(0, len(ix), bs):
        xi, xm, _ = data.batch(ix[i:i + bs])
        ps.append(torch.sigmoid(top(torch.cat([img(xi), meta(xm)], 1))).cpu().numpy())
    return metrics(data.y_np[ix], np.concatenate(ps))

def run(alpha, seed, agg, rounds=20, K=5, bs=32, lr=0.05, mu=0.1, E=1,
        data=None, verbose=True, out_dir="results/runs"):
    set_seed(seed)
    data = data or Data()
    parts = json.load(open("data/partitions.json"))[f"{alpha}_{seed}"]
    va, te = data.idx(1), data.idx(2)
    mu_eff = mu if agg in PROX else 0.0

    # Serveur: detient les labels et le modele global (top)
    top = TopModel(2 * EMB).to(DEV)
    opt_top = torch.optim.Adam(top.parameters(), lr=1e-3)
    # Modeles globaux des encodeurs (une seule instance de travail reutilisee par chaque hopital)
    img, meta = ImgEnc(EMB).to(DEV), MetaEnc(data.meta_dim, EMB).to(DEV)
    wg_img, wg_meta = get_w(img), get_w(meta)

    history = []
    for rnd in range(1, rounds + 1):
        t0 = time.time()
        d_img, d_meta, taus, ns, losses = [], [], [], [], []
        for k in np.random.permutation(K):                      # ordre aleatoire des hopitaux
            set_w(img, wg_img); set_w(meta, wg_meta)             # recoit le modele global
            img.train(); meta.train()
            opt_i = torch.optim.SGD(img.parameters(), lr=lr)
            opt_m = torch.optim.SGD(meta.parameters(), lr=lr)
            steps = 0
            for _ in range(E):
                perm = np.random.permutation(parts[k])
                for i in range(0, len(perm), bs):
                    ix = perm[i:i + bs]
                    if len(ix) < 4: continue
                    xi, xm, yb = data.batch(ix)
                    # ----- cote hopital: calcul des embeddings -----
                    e_i, e_m = img(xi), meta(xm)
                    # ----- cote serveur: recoit les embeddings, perte, gradient -----
                    h = torch.cat([e_i.detach(), e_m.detach()], 1).requires_grad_(True)
                    loss = F.binary_cross_entropy_with_logits(top(h), yb)
                    opt_top.zero_grad(); loss.backward(); opt_top.step()
                    g = h.grad                                    # gradient renvoye a l'hopital
                    # ----- cote hopital: retropropagation du gradient recu -----
                    opt_i.zero_grad(); opt_m.zero_grad()
                    torch.autograd.backward([e_i, e_m], [g[:, :EMB], g[:, EMB:]])
                    if mu_eff > 0:                                # terme proximal (FedProx)
                        for p, p0 in zip(img.parameters(), wg_img): p.grad.add_(p.detach() - p0, alpha=mu_eff)
                        for p, p0 in zip(meta.parameters(), wg_meta): p.grad.add_(p.detach() - p0, alpha=mu_eff)
                    opt_i.step(); opt_m.step()
                    steps += 1; losses.append(loss.item())
            w_i, w_m = get_w(img), get_w(meta)
            d_img.append([a - b for a, b in zip(w_i, wg_img)])
            d_meta.append([a - b for a, b in zip(w_m, wg_meta)])
            taus.append(steps); ns.append(len(parts[k]))
        # ----- agregation separee des deux types d'encodeurs -----
        wg_img = aggregate(wg_img, d_img, taus, ns, agg, lr, mu_eff)
        wg_meta = aggregate(wg_meta, d_meta, taus, ns, agg, lr, mu_eff)
        set_w(img, wg_img); set_w(meta, wg_meta)
        mv, mt = evaluate(data, img, meta, top, va), evaluate(data, img, meta, top, te)
        history.append(dict(round=rnd, train_loss=float(np.mean(losses)), val=mv, test=mt))
        if verbose:
            print(f"[{agg} a={alpha} s={seed}] round {rnd:2d} | loss={np.mean(losses):.3f} | "
                  f"val AUC={mv['auc']:.3f} | test AUC={mt['auc']:.3f} F1={mt['f1']:.3f} "
                  f"rappel={mt['recall']:.3f} | tau={taus} | {time.time()-t0:.1f}s")
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(alpha=alpha, seed=seed, agg=agg, rounds=rounds, K=K, bs=bs, lr=lr, mu=mu_eff, E=E)
    json.dump(dict(config=cfg, history=history),
              open(f"{out_dir}/{agg}_a{alpha}_s{seed}.json", "w"))
    return history

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agg", default="fedavg", choices=["fedavg", "fedprox", "fednova", "fedprox_nova"])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.1)
    a = ap.parse_args()
    run(a.alpha, a.seed, a.agg, rounds=a.rounds, lr=a.lr, mu=a.mu)