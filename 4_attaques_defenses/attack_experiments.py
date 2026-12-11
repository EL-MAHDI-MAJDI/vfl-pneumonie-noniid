import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import argparse, os
from common import Data
from vfl_attack import run_attack

ap = argparse.ArgumentParser()
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--attacks", nargs="+", default=["none", "label_flip", "backdoor", "model_poison"])
ap.add_argument("--aggs", nargs="+", default=["fedavg", "fedprox", "krum", "multikrum", "median"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--rounds", type=int, default=40)
a = ap.parse_args()
data = Data()
for atk in a.attacks:
    for seed in a.seeds:
        for agg in a.aggs:
            f = f"results/attacks/{agg}_{atk}_a{a.alpha}_s{seed}.json"
            if os.path.exists(f):
                print("deja fait:", f); continue
            run_attack(a.alpha, seed, agg, atk, rounds=a.rounds, data=data)