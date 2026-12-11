import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import argparse, socket, time
import numpy as np, torch
from common import Data, ImgEnc, MetaEnc, DEV, set_seed, dirichlet_partition
from net import send, recv, get_np, set_np

EMB = 32
ap = argparse.ArgumentParser()
ap.add_argument("--id", type=int, required=True)
ap.add_argument("--K", type=int, default=3)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--port", type=int, default=5050)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--flip", action="store_true")
a = ap.parse_args()
set_seed(a.seed + a.id)

data = Data()
parts, _ = dirichlet_partition(data, data.idx(0), a.K, a.alpha, a.seed)   # meme partition chez tous
mine = np.array(parts[a.id])
te = data.idx(2)
y_mine = data.y_np[mine]
print(f"[Hopital {a.id}] {len(mine)} patients | %pneumonie={100*y_mine.mean():.0f}"
      f"{' | MALVEILLANT (labels inverses)' if a.flip else ''}")

img, meta = ImgEnc(EMB).to(DEV), MetaEnc(data.meta_dim, EMB).to(DEV)

sock = socket.socket()
for _ in range(60):
    try:
        sock.connect(("127.0.0.1", a.port)); break
    except ConnectionRefusedError:
        time.sleep(1)
send(sock, ("HELLO", a.id))

while True:
    msg = recv(sock)
    if msg[0] == "STOP":
        break
    if msg[0] == "EVAL":                                    # seulement l'hopital 0
        set_np(img, msg[1]); set_np(meta, msg[2]); img.eval(); meta.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(te), 256):
                xi, xm, _ = data.batch(te[i:i + 256])
                out.append(torch.cat([img(xi), meta(xm)], 1).cpu().numpy())
        send(sock, ("TEST", np.concatenate(out), data.y_np[te]))
        continue
    _, rnd, w_img, w_meta = msg                             # ("ROUND", ...)
    set_np(img, w_img); set_np(meta, w_meta); img.train(); meta.train()
    perm = np.random.permutation(mine)
    batches = [perm[i:i + a.bs] for i in range(0, len(perm), a.bs) if len(perm[i:i + a.bs]) >= 4]
    send(sock, ("INFO", len(batches), len(mine)))
    opt_i = torch.optim.SGD(img.parameters(), lr=a.lr)
    opt_m = torch.optim.SGD(meta.parameters(), lr=a.lr)
    for b in batches:
        xi, xm, yb = data.batch(b)
        if a.flip:
            yb = 1.0 - yb
        e_i, e_m = img(xi), meta(xm)
        send(sock, ("EMB", e_i.detach().cpu().numpy(), e_m.detach().cpu().numpy(), yb.cpu().numpy()))
        _, g_i, g_m = recv(sock)                            # gradient recu du serveur
        opt_i.zero_grad(); opt_m.zero_grad()
        torch.autograd.backward([e_i, e_m], [torch.as_tensor(g_i, device=DEV),
                                             torch.as_tensor(g_m, device=DEV)])
        opt_i.step(); opt_m.step()
    new_i, new_m = get_np(img), get_np(meta)
    send(sock, ("DELTA", [n - o for n, o in zip(new_i, w_img)], [n - o for n, o in zip(new_m, w_meta)]))
    print(f"[Hopital {a.id}] round {rnd:2d} termine ({len(batches)} pas)")
print(f"[Hopital {a.id}] termine.")