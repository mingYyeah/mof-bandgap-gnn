"""One fixed test set per scheme, shared by every model and training size."""
import numpy as np


def split(groups: np.ndarray, scheme: str, test=0.1, val=0.1):
    """Indices (train, val, test).

    random       rows are shuffled, as in the published QMOF benchmark
    composition  MOFs with the same chemical formula never cross the split
    """
    rng = np.random.default_rng(0)
    if scheme == "random":
        order = rng.permutation(len(groups))
        rank = np.arange(len(order)) / len(order)
    elif scheme == "composition":
        names, label = np.unique(groups, return_inverse=True)
        order = np.argsort(rng.permutation(len(names))[label], kind="stable")
        rank = np.arange(len(order)) / len(order)
        # A formula belongs to the part in which its first member falls.
        g = label[order]
        first = np.r_[True, g[1:] != g[:-1]]
        rank = rank[np.maximum.accumulate(np.where(first, np.arange(len(g)), 0))]
    else:
        raise ValueError(scheme)
    parts = [order[rank >= test + val], order[(rank >= test) & (rank < test + val)],
             order[rank < test]]
    return tuple(rng.permutation(p) for p in parts)


def subset(train: np.ndarray, val: np.ndarray, n: int, seed: int):
    """Random n training crystals, with a validation set that shrinks in proportion.

    A 2,000-crystal validation set would hand a 200-crystal model far more
    labels than it is supposed to have seen.
    """
    if not n or n >= len(train):
        return train, val
    picked = np.random.default_rng(seed).choice(train, n, replace=False)
    return picked, val[:max(25, n // 8)]
