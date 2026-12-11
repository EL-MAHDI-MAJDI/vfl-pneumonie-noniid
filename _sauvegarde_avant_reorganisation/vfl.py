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
    N = float(sum(ns)); p = [n / N for n in ns]
    if agg in ("fedavg", "fedprox"):
        return [w_g[j] + sum(pk * dk[j] for pk, dk in zip(p, deltas)) for j in range(len(w_g))]
    if mu > 0:
        a = [(1 - (1 - lr * mu) ** t) / (lr * mu) for t in taus]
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

@torch.no_grad()
def ablation(data, img, meta, top, ix, bs=256):
    """AUC quand on remplace l'embedding image (ou metadonnees) par sa moyenne."""
    img.eval(); meta.eval(); top.eval()
    EI, EM = [], []
    for i in range(0, len(ix), bs):
        xi, xm, _ = data.batch(ix[i:i + bs]); EI.append(img(xi)); EM.append(meta(xm))
    EI, EM = torch.cat(EI), torch.cat(EM)
    y = data.y_np[ix]
    def auc(a, b):
        return metrics(y, torch.sigmoid(top(torch.cat([a, b], 1))).cpu().numpy())["auc"]
    return dict(auc_noimg=auc(EI.mean(0, keepdim=True).expand_as(EI), EM),
                auc_nometa=auc(EI, EM.mean(0, keepdim=True).expand_as(EM)))

def refit_eval(data, img, meta, parts, te, steps=300, lr=1e-3, bs=128):
    """Tete neuve entrainee sur les embeddings des encodeurs GLOBAUX (train de tous les hopitaux)."""
    img.eval(); meta.eval()
    tr_ix = np.concatenate([np.asarray(p) for p in parts])
    def embed(ix):
        out = []
        with torch.no_grad():
            for i in range(0, len(ix), 256):
                xi, xm, _ = data.batch(ix[i:i + 256])
                out.append(torch.cat([img(xi), meta(xm)], 1))
        return torch.cat(out)
    H, Ht = embed(tr_ix), embed(te)
    Y = data.y[torch.as_tensor(tr_ix, device=DEV)]
    def fit(cols):
        t2 = TopModel(len(cols)).to(DEV)
        opt = torch.optim.Adam(t2.parameters(), lr=lr)
        for _ in range(steps):
            b = torch.randint(0, len(H), (bs,), device=DEV)
            loss = F.binary_cross_entropy_with_logits(t2(H[b][:, cols]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        t2.eval()
        with torch.no_grad():
            p = torch.sigmoid(t2(Ht[:, cols])).cpu().numpy()
        return metrics(data.y_np[te], p)["auc"]
    return dict(full=fit(list(range(2 * EMB))), img=fit(list(range(EMB))))
def run(alpha, seed, agg, rounds=30, K=5, bs=32, lr=0.05, mu=0.1, E=1, max_steps=None,
        print_every=1, data=None, verbose=True, out_dir="results/runs"):
    set_seed(seed)
    data = data or Data()
    parts = json.load(open("data/partitions.json"))[f"{alpha}_{seed}"]
    va, te = data.idx(1), data.idx(2)
    mu_eff = mu if agg in PROX else 0.0

    top = TopModel(2 * EMB).to(DEV)
    opt_top = torch.optim.Adam(top.parameters(), lr=1e-3)
    img, meta = ImgEnc(EMB).to(DEV), MetaEnc(data.meta_dim, EMB).to(DEV)
    wg_img, wg_meta = get_w(img), get_w(meta)
    imgs = [ImgEnc(EMB).to(DEV) for _ in range(K)]
    metas = [MetaEnc(data.meta_dim, EMB).to(DEV) for _ in range(K)]

    history = []
    for rnd in range(1, rounds + 1):
        t0 = time.time()
        batches = []
        for k in range(K):
            bl = []
            for _ in range(E):
                perm = np.random.permutation(parts[k])
                bl += [perm[i:i + bs] for i in range(0, len(perm), bs) if len(perm[i:i + bs]) >= 4]
            if max_steps: bl = bl[:max_steps]            # limite des pas locaux par round
            batches.append(bl)
        taus = [len(b) for b in batches]
        for k in range(K):
            set_w(imgs[k], wg_img); set_w(metas[k], wg_meta)
            imgs[k].train(); metas[k].train()
        opt_i = [torch.optim.SGD(imgs[k].parameters(), lr=lr) for k in range(K)]
        opt_m = [torch.optim.SGD(metas[k].parameters(), lr=lr) for k in range(K)]

        losses = []; top.train()
        for s in range(max(taus)):
            act = [k for k in range(K) if s < taus[k]]
            hs, ys, embs = [], [], []
            for k in act:
                xi, xm, yb = data.batch(batches[k][s])
                e_i, e_m = imgs[k](xi), metas[k](xm)
                embs.append((e_i, e_m))
                hs.append(torch.cat([e_i.detach(), e_m.detach()], 1).requires_grad_(True))
                ys.append(yb)
            H, Y = torch.cat(hs), torch.cat(ys)
            loss = F.binary_cross_entropy_with_logits(top(H), Y)
            opt_top.zero_grad(); loss.backward(); opt_top.step()
            ntot = len(Y)
            for k, h, (e_i, e_m), yb in zip(act, hs, embs, ys):
                g = h.grad * (ntot / len(yb))
                opt_i[k].zero_grad(); opt_m[k].zero_grad()
                torch.autograd.backward([e_i, e_m], [g[:, :EMB], g[:, EMB:]])
                if mu_eff > 0:
                    for p, p0 in zip(imgs[k].parameters(), wg_img): p.grad.add_(p.detach() - p0, alpha=mu_eff)
                    for p, p0 in zip(metas[k].parameters(), wg_meta): p.grad.add_(p.detach() - p0, alpha=mu_eff)
                opt_i[k].step(); opt_m[k].step()
            losses.append(loss.item())

        ns = [len(parts[k]) for k in range(K)]
        d_img = [[a - b for a, b in zip(get_w(imgs[k]), wg_img)] for k in range(K)]
        d_meta = [[a - b for a, b in zip(get_w(metas[k]), wg_meta)] for k in range(K)]
        wg_img = aggregate(wg_img, d_img, taus, ns, agg, lr, mu_eff)
        wg_meta = aggregate(wg_meta, d_meta, taus, ns, agg, lr, mu_eff)
        set_w(img, wg_img); set_w(meta, wg_meta)
        mv, mt = evaluate(data, img, meta, top, va), evaluate(data, img, meta, top, te)
        ab = ablation(data, img, meta, top, te)
        show = verbose and (rnd % print_every == 0 or rnd == rounds)
        rf = refit_eval(data, img, meta, parts, te) if show else None
        history.append(dict(round=rnd, train_loss=float(np.mean(losses)), val=mv, test=mt, abl=ab, refit=rf))
        if show:
            print(f"[{agg} a={alpha} s={seed} ms={max_steps}] round {rnd:3d} | loss={np.mean(losses):.3f} | "
                  f"test AUC={mt['auc']:.3f} F1={mt['f1']:.3f} rappel={mt['recall']:.3f} | "
                  f"sans img={ab['auc_noimg']:.3f} sans meta={ab['auc_nometa']:.3f} | "
                  f"REFIT={rf['full']:.3f} refit-img-seule={rf['img']:.3f}")
    last = history[-5:]
    print(f"== {agg} a={alpha} s={seed} ms={max_steps} | moy. 5 derniers rounds: "
          f"test AUC={np.mean([h['test']['auc'] for h in last]):.3f} "
          f"F1={np.mean([h['test']['f1'] for h in last]):.3f} "
          f"rappel={np.mean([h['test']['recall'] for h in last]):.3f} | "
          f"sans img={np.mean([h['abl']['auc_noimg'] for h in last]):.3f} "
          f"sans meta={np.mean([h['abl']['auc_nometa'] for h in last]):.3f}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(alpha=alpha, seed=seed, agg=agg, rounds=rounds, K=K, bs=bs, lr=lr,
               mu=mu_eff, E=E, max_steps=max_steps)
    json.dump(dict(config=cfg, history=history),
              open(f"{out_dir}/{agg}_a{alpha}_s{seed}_ms{max_steps}.json", "w"))
    return history

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agg", default="fedavg", choices=["fedavg", "fedprox", "fednova", "fedprox_nova"])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--E", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--print_every", type=int, default=1)
    a = ap.parse_args()
    run(a.alpha, a.seed, a.agg, rounds=a.rounds, lr=a.lr, mu=a.mu, E=a.E,
        max_steps=a.max_steps, print_every=a.print_every)