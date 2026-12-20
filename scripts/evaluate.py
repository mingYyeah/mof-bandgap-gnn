"""Bundle the final model and write every reported number to reports/metrics.json.

Run:  python -m scripts.evaluate     (after scripts.run_all)
"""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure

from mofgap.dataset import GraphStore
from mofgap.graph import build_graph, read_qmof_cif
from mofgap.model import CrystalGraphNet
from mofgap.paths import RAW, ROOT
from mofgap.predictor import WEIGHTS, half_width
from mofgap.splits import split
from scripts.train import RUNS, predict

BINS = 5


def scores(pred, true):
    e = pred - true
    return {"mae": float(np.abs(e).mean()), "rmse": float((e ** 2).mean() ** 0.5),
            "r2": float(1 - (e ** 2).sum() / ((true - true.mean()) ** 2).sum()),
            "n": len(true)}


def bootstrap(error, n=2000):
    rng = np.random.default_rng(0)
    means = [rng.choice(error, len(error)).mean() for _ in range(n)]
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def learning_curve():
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RUNS.glob("*_s*.json"))]
    out = {}
    for r in rows:
        out.setdefault(r["split"], {}).setdefault(r["model"], {}).setdefault(
            str(r["n_train"]), []).append(r["test_mae"])
        if r["model"] == "rf":
            out[r["split"]]["constant"] = r["constant_mae"]
    return out


def unrelaxed(ids, names):
    """Graphs of the starting structures (before DFT relaxation) of the given crystals."""
    with zipfile.ZipFile(RAW / "qmof_database.zip") as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read("qmof_database/unrelaxed_structures.zip")))
    files = {f.split("/")[-1][:-4]: f for f in inner.namelist() if f.endswith(".cif")}
    for i in ids:
        if names[i] in files:
            lattice, species, coords = read_qmof_cif(inner.read(files[names[i]]).decode())
            yield i, build_graph(Structure(lattice, species, coords))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = GraphStore(device)
    y = store.target
    tr, va, te = split(store.groups, "random")
    members = [torch.load(f, weights_only=True, map_location=device)
               for f in sorted(RUNS.glob(f"gnn_random_{len(tr)}_s*.pt"))]
    nets = []
    for m in members:
        nets.append(CrystalGraphNet().to(device))
        nets[-1].load_state_dict(m["model"])

    def ensemble(s, ids):
        p = np.stack([predict(n, s, ids, m["mean"], m["std"]) for n, m in zip(nets, members)])
        return p.mean(0), p.std(0)

    # Error bar: 80% quantile of the validation error, by disagreement of the networks.
    pred, spread = ensemble(store, va)
    edges = np.quantile(spread, np.arange(1, BINS) / BINS)
    part = np.searchsorted(edges, spread)
    widths = [float(np.quantile(np.abs(pred - y[va])[part == k], 0.8)) for k in range(BINS)]

    pred, spread = ensemble(store, te)
    error = np.abs(pred - y[te])
    covered = error <= half_width(spread, edges, widths)
    rf = np.load(RUNS / f"rf_random_{len(tr)}_s0.npz")
    assert (rf["test"] == te).all()
    known = np.isin(store.groups[te], store.groups[tr])
    metrics = {
        "data": {"crystals": len(y), "train": len(tr), "val": len(va), "test": len(te)},
        "mae_by_run": learning_curve(),
        "ensemble": scores(pred, y[te]) | {
            "mae_95ci": bootstrap(error), "share_above_1eV": float((error > 1).mean())},
        "random_forest": scores(rf["pred"], y[te]),
        "interval80": {"widths": widths, "coverage": float(covered.mean())},
        "test_formula_seen_in_training": {
            "share": float(known.mean()), "mae_seen": float(error[known].mean()),
            "mae_new": float(error[~known].mean())}}
    bounds = [0, 0.5, 1, 2, 3, 4, 7]
    metrics["error_by_gap"] = [
        {"from": a, "to": b, "n": int(k.sum()), "mae": float(error[k].mean()),
         "bias": float((pred - y[te])[k].mean())}
        for a, b in zip(bounds, bounds[1:]) for k in [(y[te] >= a) & (y[te] < b)]]

    # What a user uploads is rarely DFT-relaxed. Same crystals, starting geometry:
    table = pd.read_csv(RAW / "qmof.csv", low_memory=False).set_index("qmof_id")
    names = table["name"].loc[store.ids].to_numpy()

    def from_unrelaxed(candidates):
        rows = []
        for i, graph in unrelaxed(candidates, names):
            batch = [torch.as_tensor(a, device=device) for a in graph]
            batch += [torch.zeros(len(graph[0]), dtype=torch.long, device=device), 1]
            with torch.no_grad():
                p = [n.eval()(*batch).item() * m["std"] + m["mean"]
                     for n, m in zip(nets, members)]
            rows.append([i, np.mean(p), np.std(p)])
        ids, gap, spread = np.array(rows).T
        ids = ids.astype(int)
        return ids, np.abs(gap - y[ids]), half_width(spread, edges, widths)

    # Error bars are widened until they cover 80% of the unrelaxed validation crystals.
    _, e, w = from_unrelaxed(va)
    widen = float(np.quantile(e / w, 0.8))
    ids, e, w = from_unrelaxed(te)
    where = {i: k for k, i in enumerate(te)}
    relaxed_error = error[[where[i] for i in ids]]
    experimental = (table["info.source"].loc[store.ids[ids]] == "CoRE").to_numpy()
    metrics["unrelaxed_input"] = {"widen": widen}
    for label, k in (("all", np.ones(len(ids), bool)), ("experimental_CoRE", experimental)):
        metrics["unrelaxed_input"][label] = {
            "n": int(k.sum()), "mae_unrelaxed": float(e[k].mean()),
            "mae_relaxed": float(relaxed_error[k].mean()),
            "coverage": float((e <= w)[k].mean()),
            "coverage_widened": float((e <= w * widen)[k].mean())}

    both = table.dropna(subset=["outputs.hse06.bandgap"])
    shift = both["outputs.hse06.bandgap"] - both["outputs.pbe.bandgap"]
    metrics["hse06_minus_pbe"] = {"n": len(both), "mean": float(shift.mean()),
                                  "std": float(shift.std())}

    count, edge = np.histogram(y[tr], np.arange(0, 7, 0.25))
    metrics["training_gap_histogram"] = {"width": 0.25, "left": edge[:-1].tolist(),
                                         "count": count.tolist()}

    offset = store.offset.cpu().numpy()
    atoms = store.z.cpu().numpy()
    counts = np.zeros(101, int)
    for i in tr:
        counts[np.unique(atoms[offset[i]:offset[i + 1]])] += 1
    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save({"members": [{"model": {k: v.cpu() for k, v in m["model"].items()},
                             "mean": m["mean"], "std": m["std"]} for m in members],
                "edges": edges.tolist(), "widths": widths, "widen": widen,
                "element_counts": {z: int(c) for z, c in enumerate(counts) if c}}, WEIGHTS)
    np.savez(RUNS / "ensemble_test.npz", true=y[te], gnn=pred, rf=rf["pred"])
    out = ROOT / "reports" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
