import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import argparse, os
from common import Data
from vfl import run

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["mu_sweep", "grid"])
ap.add_argument("--mu", type=float, default=0.1)
ap.add_argument("--rounds", type=int, default=40)
a = ap.parse_args()
data = Data()

def go(agg, alpha, seed, mu, out_dir):
    f = f"{out_dir}/{agg}_a{alpha}_s{seed}_msNone.json"
    if os.path.exists(f):
        print("deja fait:", f); return
    run(alpha, seed, agg, rounds=a.rounds, mu=mu, data=data, verbose=False, out_dir=out_dir)

if a.mode == "mu_sweep":                      # reglage de mu, seed 0 seulement
    for alpha in [0.5, 0.1]:
        go("fedavg", alpha, 0, 0.0, "results/mu_sweep/ref")
        for mu in [0.01, 0.1, 1.0]:
            go("fedprox", alpha, 0, mu, f"results/mu_sweep/mu{mu}")
else:                                         # grille complete
    for alpha in [0.5, 0.1, 1.0]:
        for seed in [0, 1, 2, 3, 4]:
            for agg in ["fedavg", "fedprox", "fednova", "fedprox_nova"]:
                go(agg, alpha, seed, a.mu, "results/runs_grid")