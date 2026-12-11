import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import os, re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score

ROOT = "."
df = pd.read_csv("data/Comprehensive_Metadata.csv")
print("Shape:", df.shape)
print("\nColonnes:", list(df.columns))
print("\nLabels:\n", df["Label"].value_counts())
print("\nSplit x Label:\n", pd.crosstab(df["Dataset_type"], df["Label"]))
print("\nValeurs manquantes:\n", df.isna().sum())

# --- 1. Correspondance images <-> metadonnees
paths = {}
for dp, _, files in os.walk(os.path.join(ROOT, "data/Xray-images")):
    for f in files:
        if f.lower().endswith((".jpeg", ".jpg", ".png")):
            paths.setdefault(f, []).append(os.path.join(dp, f))
print("\nImages sur disque:", len(paths))
dups = [k for k, v in paths.items() if len(v) > 1]
print("Noms d'image presents en double sur disque:", len(dups))
missing = df[~df["X_ray_image_name"].isin(paths)]
print("Lignes sans image sur disque:", len(missing))
print("Noms dupliques dans le CSV:", df["X_ray_image_name"].duplicated().sum())

# --- 2. Identifiant patient
def patient_id(name):
    m = re.match(r"(person\d+)_", name)
    if m: return m.group(1)
    m = re.search(r"(IM-\d+)", name)
    if m: return m.group(1)
    return name
df["patient"] = df["X_ray_image_name"].map(patient_id)
print("\nPatients uniques:", df["patient"].nunique(), "pour", len(df), "images")
both = set(df[df.Dataset_type == "TRAIN"].patient) & set(df[df.Dataset_type == "TEST"].patient)
print("Patients presents a la fois en TRAIN et TEST:", len(both))
print("Patients ayant des labels differents:",
      (df.groupby("patient")["Label"].nunique() > 1).sum())

# --- 3. Description des features
print("\nAge:\n", df["Age"].describe())
print("\nGender:\n", df["Gender"].value_counts())
print("\nLocation:\n", df["Location"].value_counts())
sym = pd.concat([df[f"Symptom_{i}"] for i in range(1, 5)]).dropna()
print("\nSymptomes:\n", sym.value_counts())
print("\nWBC / CRP par classe:")
print(df.groupby("Label")[["WBC_Count", "CRP_Level"]].describe().T)

# --- 4. Test de fuite : metadonnees seules (split par patient)
y = (df["Label"] == "Pnemonia").astype(int).values
sym_cols = [f"Symptom_{i}" for i in range(1, 5)]
symptoms = sorted(sym.unique())
X = pd.DataFrame({"Age": df["Age"], "male": (df["Gender"] == "Male").astype(int),
                  "WBC": df["WBC_Count"], "CRP": df["CRP_Level"]})
for s in symptoms:
    X["sym_" + s] = df[sym_cols].eq(s).any(axis=1).astype(int)
X = pd.concat([X, pd.get_dummies(df["Location"], prefix="loc")], axis=1).fillna(0)

def evaluate(cols, title):
    gkf = GroupKFold(n_splits=5)
    p = cross_val_predict(GradientBoostingClassifier(random_state=0), X[cols], y,
                          cv=gkf, groups=df["patient"], method="predict_proba")[:, 1]
    print(f"{title:35s} AUC={roc_auc_score(y, p):.4f}  F1={f1_score(y, p > 0.5):.4f}")

print("\n=== Test de fuite (metadonnees seules, CV par patient) ===")
evaluate(list(X.columns), "Toutes les features")
evaluate([c for c in X.columns if c not in ["CRP"]], "Sans CRP")
evaluate([c for c in X.columns if c not in ["CRP", "WBC"]], "Sans CRP ni WBC")
evaluate([c for c in X.columns if c.startswith("sym_")], "Symptomes seuls")
evaluate(["CRP"], "CRP seule")
print("\nAUC par feature numerique:")
for c in ["Age", "WBC", "CRP"]:
    print(f"  {c}: {roc_auc_score(y, X[c]):.4f}")