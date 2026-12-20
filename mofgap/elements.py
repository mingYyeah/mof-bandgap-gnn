"""Tabulated properties of the elements (no DFT output involved)."""
import warnings

import numpy as np
from pymatgen.core import Element

MAX_Z = 100
NAMES = ["Z", "group", "row", "electronegativity", "atomic_radius", "mass", "mendeleev",
         "valence_s", "valence_p", "valence_d", "valence_f", "is_metal"]


def _valence(el, orbital):
    """Electrons in the outermost shell of the given type."""
    shells = [(n, e) for n, kind, e in el.full_electronic_structure if kind == orbital]
    return max(shells)[1] if shells else 0


def property_table() -> np.ndarray:
    """(MAX_Z + 1, len(NAMES)); missing values are filled with the column median."""
    table = np.full((MAX_Z + 1, len(NAMES)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for z in range(1, MAX_Z + 1):
            el = Element.from_Z(z)
            table[z] = [z, el.group, el.row, el.X, el.atomic_radius or np.nan,
                        float(el.atomic_mass), el.mendeleev_no,
                        *(_valence(el, o) for o in "spdf"), el.is_metal]
    return np.where(np.isnan(table), np.nanmedian(table, axis=0), table)


def one_hot_table() -> np.ndarray:
    """Input features of the neural network for each atomic number."""
    p = property_table()
    scaled = (p - p[1:].mean(0)) / p[1:].std(0)
    group = np.eye(19)[p[:, 1].astype(int)]
    row = np.eye(10)[p[:, 2].astype(int)]
    out = np.hstack([scaled, group, row]).astype(np.float32)
    out[0] = 0
    return out
