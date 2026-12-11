import subprocess, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, default=3)
ap.add_argument("--rounds", type=int, default=20)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--malicious", type=int, default=-1, help="id de l'hopital qui inverse ses labels")
a = ap.parse_args()
procs = [subprocess.Popen([sys.executable, "server.py", "--K", str(a.K), "--rounds", str(a.rounds)])]
for k in range(a.K):
    cmd = [sys.executable, "client.py", "--id", str(k), "--K", str(a.K), "--alpha", str(a.alpha)]
    if k == a.malicious:
        cmd.append("--flip")
    procs.append(subprocess.Popen(cmd))
for p in procs:
    p.wait()