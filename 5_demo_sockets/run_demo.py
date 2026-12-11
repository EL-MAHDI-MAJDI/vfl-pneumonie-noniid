import os, sys  # --- ajoute par reorganize.py : acces a lib/ + dossier de travail = racine du projet ---
_RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(_RACINE, "lib"))
os.chdir(_RACINE)
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # ajoute par reorganize.py
import subprocess, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, default=3)
ap.add_argument("--rounds", type=int, default=20)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--malicious", type=int, default=-1, help="id de l'hopital qui inverse ses labels")
a = ap.parse_args()
procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "serveur.py"), "--K", str(a.K), "--rounds", str(a.rounds)])]
for k in range(a.K):
    cmd = [sys.executable, os.path.join(HERE, "client.py"), "--id", str(k), "--K", str(a.K), "--alpha", str(a.alpha)]
    if k == a.malicious:
        cmd.append("--flip")
    procs.append(subprocess.Popen(cmd))
for p in procs:
    p.wait()