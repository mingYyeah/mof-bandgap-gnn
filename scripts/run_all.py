"""Every training run of the project, one after another (about 2 h on an RTX 4060).

Finished runs are skipped, so it can be interrupted and restarted.
Run:  python -m scripts.run_all
"""
import json
import subprocess
import sys
import time

from mofgap.paths import ROOT

RUNS = ROOT / "runs"
# (split, training crystals, epochs, seeds); 0 = the whole training set
PLAN = [("random", 200, 200, 3), ("random", 2000, 100, 3),
        ("random", 0, 100, 3), ("composition", 0, 100, 1)]


def done(split, n, epochs, seed):
    for f in RUNS.glob(f"gnn_{split}_{n or '*'}_s{seed}.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["epochs"] == epochs and (n or r["n_train"] > 2000):
            return True
    return False


def call(*args):
    print(f"[{time.strftime('%H:%M')}]", *args, flush=True)
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    call("scripts.baseline", "--split", "random", "--sizes", 200, 2000, 0, "--seeds", 3)
    call("scripts.baseline", "--split", "composition", "--sizes", 0, "--seeds", 1)
    for split, n, epochs, seeds in PLAN:
        for seed in range(seeds):
            if not done(split, n, epochs, seed):
                call("scripts.train", "--split", split, "--n", n, "--epochs", epochs,
                     "--seed", seed)
    print("ALL DONE", flush=True)
