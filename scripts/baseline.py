"""Random forest on hand-made composition features, same splits as the network.

Run:  python -m scripts.baseline --split random --sizes 200 2000 0
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from mofgap.dataset import GraphStore
from mofgap.paths import ROOT
from mofgap.splits import split, subset

RUNS = ROOT / "runs"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "composition"], default="random")
    p.add_argument("--sizes", type=int, nargs="+", default=[200, 2000, 0])
    p.add_argument("--seeds", type=int, default=1)
    a = p.parse_args()
    store = GraphStore()
    tr, va, te = split(store.groups, a.split)
    y = store.target
    RUNS.mkdir(exist_ok=True)
    constant = float(np.abs(y[te] - np.median(y[tr])).mean())
    print(f"always predicting the median: test MAE {constant:.3f} eV")
    for n in a.sizes:
        for seed in range(a.seeds):
            ids, _ = subset(tr, va, n, seed)
            rf = RandomForestRegressor(300, max_features=0.33, n_jobs=8, random_state=seed)
            pred = rf.fit(store.features[ids], y[ids]).predict(store.features[te])
            mae = float(np.abs(pred - y[te]).mean())
            name = f"rf_{a.split}_{len(ids)}_s{seed}"
            np.savez(RUNS / f"{name}.npz", test=te, pred=pred)
            (RUNS / f"{name}.json").write_text(json.dumps({
                "model": "rf", "split": a.split, "n_train": len(ids), "seed": seed,
                "test_mae": mae, "constant_mae": constant}), encoding="utf-8")
            print(f"{name}: test MAE {mae:.3f} eV")


if __name__ == "__main__":
    main()
