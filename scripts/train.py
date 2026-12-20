"""Train the graph network on N randomly chosen training crystals.

Run:  python -m scripts.train --n 2000 --epochs 60 --seed 0 --split random
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from mofgap.dataset import GraphStore
from mofgap.model import CrystalGraphNet
from mofgap.paths import ROOT
from mofgap.splits import split, subset

RUNS = ROOT / "runs"


@torch.no_grad()
def predict(model, store, crystals, mean, std, batch=256):
    model.eval()
    order = torch.as_tensor(crystals, device=store.device)
    with torch.autocast(store.device, dtype=torch.bfloat16, enabled=store.device == "cuda"):
        out = [model(*store.batch(b)).float() for b in order.split(batch)]
    return (torch.cat(out) * std + mean).cpu().numpy()


def train(store, train_idx, val_idx, epochs, seed, batch=64, lr=2e-3, log=print):
    torch.manual_seed(seed)
    model = CrystalGraphNet().to(store.device)
    ids = torch.as_tensor(train_idx, device=store.device)
    mean, std = float(store.y[ids].mean()), float(store.y[ids].std())
    steps = max(1, len(ids) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=0.15)
    best, state, history, start = np.inf, None, [], time.time()
    for epoch in range(epochs):
        model.train()
        order = ids[torch.randperm(len(ids), device=store.device)]
        running = 0.0
        for i in range(steps):
            b = order[i * batch:(i + 1) * batch]
            with torch.autocast(store.device, dtype=torch.bfloat16,
                                enabled=store.device == "cuda"):
                out = model(*store.batch(b))
            loss = torch.nn.functional.l1_loss(out.float(), (store.y[b] - mean) / std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            running += loss.detach() * std / steps
        val = float(np.abs(predict(model, store, val_idx, mean, std) - store.target[val_idx]).mean())
        history.append([float(running), val])
        if val < best:
            best, state = val, copy.deepcopy(model.state_dict())
        log(f"epoch {epoch + 1:3d}  train {history[-1][0]:.3f}  val {val:.3f} eV  "
            f"{time.time() - start:.0f} s")
    model.load_state_dict(state)
    return model, mean, std, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=0, help="training crystals, 0 = all")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=["random", "composition"], default="random")
    a = p.parse_args()
    store = GraphStore("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = split(store.groups, a.split)
    tr, va = subset(tr, va, a.n, a.seed)
    start = time.time()
    model, mean, std, history = train(store, tr, va, a.epochs, a.seed)
    pred = predict(model, store, te, mean, std)
    mae = float(np.abs(pred - store.target[te]).mean())
    RUNS.mkdir(exist_ok=True)
    name = f"gnn_{a.split}_{len(tr)}_s{a.seed}"
    torch.save({"model": model.state_dict(), "mean": mean, "std": std}, RUNS / f"{name}.pt")
    np.savez(RUNS / f"{name}.npz", test=te, pred=pred)
    (RUNS / f"{name}.json").write_text(json.dumps({
        "model": "gnn", "split": a.split, "n_train": len(tr), "seed": a.seed, "epochs": a.epochs,
        "test_mae": mae, "val_mae": min(h[1] for h in history), "history": history,
        "seconds": time.time() - start}), encoding="utf-8")
    print(f"{name}: test MAE {mae:.3f} eV, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
