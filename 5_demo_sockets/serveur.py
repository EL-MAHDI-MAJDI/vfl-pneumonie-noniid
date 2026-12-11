import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import argparse, socket
import numpy as np, torch, torch.nn.functional as F
from common import ImgEnc, MetaEnc, TopModel, DEV, set_seed, metrics
from net import send, recv, get_np, set_np

EMB = 32
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5050)
ap.add_argument("--K", type=int, default=3)
ap.add_argument("--rounds", type=int, default=20)
ap.add_argument("--meta_dim", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
set_seed(a.seed)

img, meta = ImgEnc(EMB).to(DEV), MetaEnc(a.meta_dim, EMB).to(DEV)
top = TopModel(2 * EMB).to(DEV)
opt_top = torch.optim.Adam(top.parameters(), lr=1e-3)

srv = socket.socket();
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", a.port));
srv.listen(a.K)
print(f"[Serveur] en attente de {a.K} hopitaux sur le port {a.port}...")
clients = {}
while len(clients) < a.K:
    c, addr = srv.accept()
    tag, cid = recv(c)
    clients[cid] = c
    print(f"[Serveur] hopital {cid} connecte ({len(clients)}/{a.K})")
conns = [clients[k] for k in range(a.K)]

for rnd in range(1, a.rounds + 1):
    w_img, w_meta = get_np(img), get_np(meta)
    for c in conns:
        send(c, ("ROUND", rnd, w_img, w_meta))
    infos = [recv(c) for c in conns]                       # ("INFO", tau, n)
    taus, ns = [i[1] for i in infos], [i[2] for i in infos]
    losses = []
    top.train()
    for s in range(max(taus)):
        act = [k for k in range(a.K) if s < taus[k]]
        msgs = [recv(conns[k]) for k in act]               # ("EMB", e_i, e_m, y)
        parts = [torch.as_tensor(np.concatenate([m[1], m[2]], 1), device=DEV) for m in msgs]
        sizes = [len(p) for p in parts]
        H = torch.cat(parts).requires_grad_(True)
        Y = torch.as_tensor(np.concatenate([m[3] for m in msgs]), device=DEV).float()
        loss = F.binary_cross_entropy_with_logits(top(H), Y)
        opt_top.zero_grad(); loss.backward(); opt_top.step()
        losses.append(loss.item())
        ntot, off = sum(sizes), 0
        for k, n in zip(act, sizes):                       # gradient renvoye a chaque hopital
            g = (H.grad[off:off + n] * (ntot / n)).cpu().numpy(); off += n
            send(conns[k], ("GRAD", g[:, :EMB], g[:, EMB:]))
    deltas = [recv(c) for c in conns]                      # ("DELTA", d_img, d_meta)
    p = np.array(ns, dtype=float) / sum(ns)
    new_img = [g + sum(pk * d[1][j] for pk, d in zip(p, deltas)) for j, g in enumerate(w_img)]
    new_meta = [g + sum(pk * d[2][j] for pk, d in zip(p, deltas)) for j, g in enumerate(w_meta)]
    set_np(img, new_img); set_np(meta, new_meta)
    # evaluation: l'hopital 0 envoie les embeddings du jeu de test
    send(conns[0], ("EVAL", new_img, new_meta))
    _, Ht, yt = recv(conns[0])
    top.eval()
    with torch.no_grad():
        pt = torch.sigmoid(top(torch.as_tensor(Ht, device=DEV))).cpu().numpy()
    m = metrics(np.asarray(yt), pt)
    print(f"[Serveur] round {rnd:2d} | tau={taus} n={ns} | loss={np.mean(losses):.3f} | "
          f"test AUC={m['auc']:.3f} F1={m['f1']:.3f} rappel={m['recall']:.3f}")

for c in conns:
    send(c, ("STOP",)); c.close()
print("[Serveur] termine.")