"""Hand-made features for the random forest: composition statistics and density."""
import numpy as np

from .elements import NAMES, property_table

FEATURES = [f"{s}_{n}" for s in ("mean", "std", "min", "max") for n in NAMES] + [
    "n_elements", "density", "volume_per_atom", "fraction_metal"]
_TABLE = property_table()


def describe(z: np.ndarray, volume: float) -> np.ndarray:
    p = _TABLE[z]
    mass = p[:, NAMES.index("mass")].sum()
    return np.concatenate([
        p.mean(0), p.std(0), p.min(0), p.max(0),
        [len(np.unique(z)), mass * 1.66054 / volume, volume / len(z),
         p[:, NAMES.index("is_metal")].mean()]]).astype(np.float32)
