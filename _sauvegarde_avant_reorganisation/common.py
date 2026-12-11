import random
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class Data:
    def __init__(self, path="data/processed.npz"):
        d = np.load(path, allow_pickle=True)
        self.img = torch.from_numpy(d["img"]).to(DEV)            # uint8 (N,128,128)
        self.meta = torch.from_numpy(d["meta"]).to(DEV)          # float32 (N,20)
        self.y = torch.from_numpy(d["y"]).float().to(DEV)
        self.y_np = d["y"]; self.split = d["split"]; self.patient = d["patient"]
        self.meta_dim = self.meta.shape[1]

    def idx(self, k):                      # 0=train, 1=val, 2=test
        return np.where(self.split == k)[0]

    def batch(self, ix):
        t = torch.as_tensor(np.asarray(ix), device=DEV)
        x = ((self.img[t].float() / 255.0 - 0.5) / 0.5).unsqueeze(1)
        return x, self.meta[t], self.y[t]

# ---------- Modeles (GroupNorm: pas de BatchNorm, fragile en FL non-IID) ----------
class ImgEnc(nn.Module):
    def __init__(self, emb=32):
        super().__init__()
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.ReLU()]
        self.net = nn.Sequential(
            *blk(1, 16), nn.MaxPool2d(2), *blk(16, 32), nn.MaxPool2d(2),
            *blk(32, 64), nn.MaxPool2d(2), *blk(64, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, emb), nn.ReLU())
    def forward(self, x): return self.net(x)

class MetaEnc(nn.Module):
    def __init__(self, in_dim, emb=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, emb), nn.ReLU())
    def forward(self, x): return self.net(x)

class TopModel(nn.Module):               # modele global du serveur
    def __init__(self, in_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, h): return self.net(h).squeeze(1)

class Central(nn.Module):                # baselines centralisees
    def __init__(self, kind, meta_dim, emb=32):
        super().__init__()
        self.kind = kind
        n = 0
        if kind in ("image", "multi"): self.img = ImgEnc(emb); n += emb
        if kind in ("meta", "multi"): self.meta = MetaEnc(meta_dim, emb); n += emb
        self.head = TopModel(n)
    def forward(self, x_img, x_meta):
        z = []
        if self.kind in ("image", "multi"): z.append(self.img(x_img))
        if self.kind in ("meta", "multi"): z.append(self.meta(x_meta))
        return self.head(torch.cat(z, 1))

# ---------- Metriques ----------
def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

# ---------- Partition non-IID (Dirichlet, au niveau patient) ----------
def dirichlet_partition(data, train_idx, K, alpha, seed):
    rng = np.random.default_rng(seed)
    up = {}
    for i in train_idx:
        up.setdefault(data.patient[i], [int(data.y_np[i]), []])[1].append(int(i))
    for min_size in (150, 100, 60, 30):
        for _ in range(1000):
            parts = [[] for _ in range(K)]
            for c in (0, 1):
                pl = np.array([p for p, (l, _) in up.items() if l == c])
                rng.shuffle(pl)
                props = rng.dirichlet([alpha] * K)
                cuts = (np.cumsum(props) * len(pl)).astype(int)[:-1]
                for k, chunk in enumerate(np.split(pl, cuts)):
                    for p in chunk: parts[k].extend(up[p][1])
            if min(len(x) for x in parts) >= min_size:
                return parts, min_size
    raise RuntimeError("Partition impossible")