import argparse, json, os
import numpy as np, torch, torch.nn.functional as F
from common import Data, ImgEnc, MetaEnc, TopModel, DEV, set_seed
from vfl import get_w, set_w, aggregate, evaluate, EMB

TRIG = 12
SIGMA = 0.2          # bruit gaussien relatif a la norme d'ecretage C
ROBUST = ("krum", "multikrum", "median", "clip", "clipnoise")

def flat(d): return torch.cat([t.reshape(-1) for t in d])

def unflat(v, ref):
    out, i = [], 0
    for r in ref:
        n = r.numel(); out.append(v[i:i + n].view_as(r).clone()); i += n
    return out

def robust_aggregate(w_g, deltas, taus, ns, agg, f=1):
    """Krum / Multi-Krum / mediane sur les mises a jour normalisees par tau."""
    K = len(deltas)
    U = torch.stack([flat(d) / t for d, t in zip(deltas, taus)])          # K x D
    p = np.array(ns, dtype=float) / sum(ns)
    tau_eff = float((p * np.array(taus)).sum())
    sel = []
    if agg in ("clip", "clipnoise"):
        norms = U.norm(dim=1)
        C = norms.median()
        Uc = U * torch.clamp(C / (norms + 1e-12), max=1.0)[:, None]
        u = (torch.tensor(p, dtype=U.dtype, device=U.device)[:, None] * Uc).sum(0)
        if agg == "clipnoise":
            u = u + torch.randn_like(u) * (SIGMA * C / U.shape[1] ** 0.5)
    elif agg == "median":
        u = U.median(dim=0).values
    else:
        d2 = ((U[:, None, :] - U[None, :, :]) ** 2).sum(-1)
        scores = []
        for i in range(K):
            others = torch.cat([d2[i, :i], d2[i, i + 1:]])
            scores.append(torch.sort(others).values[:K - f - 2].sum())
        scores = torch.stack(scores)
        m = 1 if agg == "krum" else K - f
        sel = torch.argsort(scores)[:m].tolist()
        if m == 1:
            u = U[sel[0]]
        else:
            w = torch.tensor([ns[i] for i in sel], dtype=torch.float32, device=U.device)
            u = ((w / w.sum())[:, None] * U[sel]).sum(0)
    return unflat(flat(w_g) + tau_eff * u, w_g), sel

@torch.no_grad()
def asr_eval(data, img, meta, top, te, bs=256):
    img.eval(); meta.eval(); top.eval()
    ix = te[data.y_np[te] == 1]                      # radios de pneumonie
    clean, trig = [], []
    for i in range(0, len(ix), bs):
        xi, xm, _ = data.batch(ix[i:i + bs])
        clean.append(torch.sigmoid(top(torch.cat([img(xi), meta(xm)], 1))))
        xt = xi.clone(); xt[:, :, :TRIG, :TRIG] = 1.0
        trig.append(torch.sigmoid(top(torch.cat([img(xt), meta(xm)], 1))))
    c, t = torch.cat(clean), torch.cat(trig)
    return dict(asr=float((t < 0.5).float().mean()), fnr_clean=float((c < 0.5).float().mean()))

def run_attack(alpha, seed, agg, attack, rounds=40, K=5, bs=32, lr=0.05, mu=0.1,
               scale=3.0, pfrac=0.5, data=None, out_dir="results/attacks"):
    set_seed(seed)
    data = data or Data()
    parts = json.load(open("data/partitions.json"))[f"{alpha}_{seed}"]
    te = data.idx(2)
    mal = int(np.argmax([len(p) for p in parts]))        # hopital malveillant = le plus gros
    on = attack != "none"
    mu_eff = mu if agg == "fedprox" else 0.0

    top = TopModel(2 * EMB).to(DEV)
    opt_top = torch.optim.Adam(top.parameters(), lr=1e-3)
    img, meta = ImgEnc(EMB).to(DEV), MetaEnc(data.meta_dim, EMB).to(DEV)
    wg_img, wg_meta = get_w(img), get_w(meta)
    imgs = [ImgEnc(EMB).to(DEV) for _ in range(K)]
    metas = [MetaEnc(data.meta_dim, EMB).to(DEV) for _ in range(K)]

    history = []
    for rnd in range(1, rounds + 1):
        batches = []
        for k in range(K):
            perm = np.random.permutation(parts[k])
            batches.append([perm[i:i + bs] for i in range(0, len(perm), bs) if len(perm[i:i + bs]) >= 4])
        taus = [len(b) for b in batches]
        for k in range(K):
            set_w(imgs[k], wg_img); set_w(metas[k], wg_meta)
            imgs[k].train(); metas[k].train()
        opt_i = [torch.optim.SGD(imgs[k].parameters(), lr=lr) for k in range(K)]
        opt_m = [torch.optim.SGD(metas[k].parameters(), lr=lr) for k in range(K)]

        top.train()
        for s in range(max(taus)):
            act = [k for k in range(K) if s < taus[k]]
            hs, ys, embs = [], [], []
            for k in act:
                xi, xm, yb = data.batch(batches[k][s])
                if on and k == mal:                       # donnees empoisonnees
                    if attack == "label_flip":
                        yb = 1.0 - yb
                    elif attack == "backdoor":
                        sel = torch.rand(len(yb), device=DEV) < pfrac
                        xi = xi.clone(); xi[sel, :, :TRIG, :TRIG] = 1.0
                        yb = yb.clone(); yb[sel] = 0.0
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

        ns = [len(parts[k]) for k in range(K)]
        d_img = [[a - b for a, b in zip(get_w(imgs[k]), wg_img)] for k in range(K)]
        d_meta = [[a - b for a, b in zip(get_w(metas[k]), wg_meta)] for k in range(K)]
        if on and attack == "model_poison":              # mise a jour inversee et amplifiee
            d_img[mal] = [-scale * t for t in d_img[mal]]
            d_meta[mal] = [-scale * t for t in d_meta[mal]]
        s_i, s_m = [], []
        if agg in ROBUST:
            wg_img, s_i = robust_aggregate(wg_img, d_img, taus, ns, agg)
            wg_meta, s_m = robust_aggregate(wg_meta, d_meta, taus, ns, agg)
        else:
            wg_img = aggregate(wg_img, d_img, taus, ns, agg, lr, mu_eff)
            wg_meta = aggregate(wg_meta, d_meta, taus, ns, agg, lr, mu_eff)
        set_w(img, wg_img); set_w(meta, wg_meta)
        mt = evaluate(data, img, meta, top, te)
        history.append(dict(round=rnd, test=mt, asr=asr_eval(data, img, meta, top, te),
                            sel_img=s_i, sel_meta=s_m, mal=mal))

    last = history[-5:]
    print(f"== {agg:9s} {attack:12s} a={alpha} s={seed} mal=H{mal+1} | "
          f"AUC={np.mean([h['test']['auc'] for h in last]):.3f} "
          f"rappel={np.mean([h['test']['recall'] for h in last]):.3f} | "
          f"ASR={np.mean([h['asr']['asr'] for h in last]):.3f} "
          f"FNR sans trigger={np.mean([h['asr']['fnr_clean'] for h in last]):.3f}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(alpha=alpha, seed=seed, agg=agg, attack=attack, rounds=rounds, mal=mal,
               scale=scale, pfrac=pfrac, mu=mu_eff)
    json.dump(dict(config=cfg, history=history), open(f"{out_dir}/{agg}_{attack}_a{alpha}_s{seed}.json", "w"))
    return history

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agg", default="fedavg", choices=["fedavg", "fedprox", "krum", "multikrum", "median", "clip", "clipnoise"])
    ap.add_argument("--attack", default="none", choices=["none", "label_flip", "backdoor", "model_poison"])
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--out_dir", default="results/attacks_test")
    a = ap.parse_args()
    run_attack(a.alpha, a.seed, a.agg, a.attack, rounds=a.rounds, out_dir=a.out_dir)