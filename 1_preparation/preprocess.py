import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import os, re, json, argparse
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score

SEED, IMG = 42, 128
SYM_COLS = [f"Symptom_{i}" for i in range(1, 5)]
SYMS = ["Fatigue", "Fever", "Shortness of breath", "Cough",
        "Chest pain", "No symptoms", "Mild cough"]

def patient_id(name):
    m = re.match(r"(person\d+)_", name)
    if m: return m.group(1)
    m = re.search(r"(IM-\d+)", name)
    return m.group(1) if m else name

def load_clean():
    df = pd.read_csv("data/Comprehensive_Metadata.csv")
    paths = {}
    for dp, _, fs in os.walk("data/Xray-images"):
        for f in fs:
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                paths[f] = os.path.join(dp, f)
    miss = df[~df.X_ray_image_name.isin(paths)]
    print("Lignes sans image (supprimees):", list(miss.X_ray_image_name))
    df = df[df.X_ray_image_name.isin(paths)].copy()
    df["path"] = df.X_ray_image_name.map(paths)
    df["patient"] = df.X_ray_image_name.map(patient_id)
    df["y"] = (df.Label == "Pnemonia").astype(int)

    # Retirer du TRAIN les patients presents aussi dans TEST
    test_pat = set(df[df.Dataset_type == "TEST"].patient)
    bad = (df.Dataset_type == "TRAIN") & df.patient.isin(test_pat)
    print("Images TRAIN retirees (patients aussi en TEST):", int(bad.sum()))
    df = df[~bad].reset_index(drop=True)

    # split: 0=train, 1=val (par patient), 2=test
    split = np.full(len(df), 2)
    tr = np.where(df.Dataset_type == "TRAIN")[0]
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(sgkf.split(tr, df.y.values[tr], df.patient.values[tr]))
    split[tr[tr_idx]] = 0
    split[tr[va_idx]] = 1
    df["split"] = split
    return df

def build_meta(df, sym_q, wbc_noise):
    rng = np.random.default_rng(SEED)
    n = len(df)
    sym = np.stack([df[SYM_COLS].eq(s).any(axis=1).values for s in SYMS], 1).astype("float32")
    # symptomes remplaces par ceux d'un patient tire au hasard (dossiers peu fiables)
    mask = rng.random(n) < sym_q
    sym[mask] = sym[rng.integers(0, n, mask.sum())]
    wbc = df.WBC_Count.values + rng.normal(0, wbc_noise, n)   # CRP supprimee
    age = df.Age.values.astype("float64")
    trn = df.split.values == 0
    age = (age - age[trn].mean()) / age[trn].std()
    wbc = (wbc - wbc[trn].mean()) / wbc[trn].std()
    male = (df.Gender == "Male").values.astype("float32")
    locs = sorted(df.Location.unique())
    loc = np.stack([(df.Location == l).values for l in locs], 1).astype("float32")
    cols = ["age", "wbc", "male"] + ["sym_" + s for s in SYMS] + ["loc_" + l for l in locs]
    X = np.column_stack([age, wbc, male, sym, loc]).astype("float32")
    return X, cols

def meta_only_score(X, df):
    s = df.split.values
    clf = GradientBoostingClassifier(random_state=0).fit(X[s == 0], df.y.values[s == 0])
    out = {}
    for name, k in [("val", 1), ("test", 2)]:
        p = clf.predict_proba(X[s == k])[:, 1]
        out[name] = (roc_auc_score(df.y.values[s == k], p),
                     f1_score(df.y.values[s == k], p > 0.5))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--sym_q", type=float, default=0.7)
    ap.add_argument("--wbc_noise", type=float, default=6.0)
    a = ap.parse_args()

    df = load_clean()
    print("\nTaille par split / classe:")
    print(pd.crosstab(df.split.map({0: "train", 1: "val", 2: "test"}), df.Label))

    if a.calibrate:
        print("\nsym_q  wbc_noise | val AUC / F1   | test AUC / F1")
        for q in [0.5, 0.6, 0.7, 0.8]:
            for nz in [4, 6, 8]:
                X, _ = build_meta(df, q, nz)
                r = meta_only_score(X, df)
                print(f"{q:5.1f}  {nz:8.1f} | {r['val'][0]:.3f} / {r['val'][1]:.3f} | "
                      f"{r['test'][0]:.3f} / {r['test'][1]:.3f}")
        raise SystemExit

    X_meta, cols = build_meta(df, a.sym_q, a.wbc_noise)
    print("\nMetadonnees seules:", meta_only_score(X_meta, df))

    imgs = np.zeros((len(df), IMG, IMG), dtype="uint8")
    for i, p in enumerate(tqdm(df.path.values, desc="Images")):
        im = Image.open(p).convert("L").resize((IMG, IMG), Image.Resampling.BILINEAR)
        imgs[i] = np.asarray(im)

    os.makedirs("data", exist_ok=True)
    np.savez_compressed("data/processed.npz", img=imgs, meta=X_meta,
                        y=df.y.values.astype("int64"), split=df.split.values,
                        patient=df.patient.values, name=df.X_ray_image_name.values)
    json.dump({"meta_columns": cols, "sym_q": a.sym_q, "wbc_noise": a.wbc_noise,
               "img_size": IMG}, open("data/config.json", "w"), indent=2)
    print("Sauvegarde: data/processed.npz", imgs.shape, X_meta.shape)