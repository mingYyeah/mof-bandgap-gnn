"""Crystal structure -> graph. Only element types and geometry are used.

The QMOF CIFs also carry DFT charges and spins. They come from the same
calculation as the band gap, so using them would leak the answer.
"""
import warnings

import numpy as np
from pymatgen.core import Lattice, Structure

NEIGHBOURS = 12
CUTOFF = 8.0  # angstrom


def read_qmof_cif(text: str):
    """Fast reader for the P1 CIFs shipped with QMOF -> (lattice, elements, fractional coords)."""
    cell, columns, species, coords = {}, [], [], []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("_cell_length_") or line.startswith("_cell_angle_"):
            key, value = line.split()
            cell[key] = float(value)
        elif line.startswith("_atom_site_"):
            columns.append(line)
        elif columns and line and line[0] not in "#_" and line != "loop_":
            row = dict(zip(columns, line.split()))
            species.append(row["_atom_site_type_symbol"])
            coords.append([float(row[f"_atom_site_fract_{x}"]) for x in "xyz"])
    lattice = Lattice.from_parameters(
        *(cell[f"_cell_length_{x}"] for x in "abc"),
        *(cell[f"_cell_angle_{x}"] for x in ("alpha", "beta", "gamma")))
    return lattice, species, np.array(coords)


def read_any_cif(text: str) -> Structure:
    """General reader for user uploads (handles symmetry)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = Structure.from_str(text, fmt="cif", primitive=True)
    if not structure.is_ordered:
        raise ValueError("The structure is disordered (partial occupancies).")
    return structure


def build_graph(structure: Structure):
    """Atomic numbers (N,), neighbour index (N, 12) and distance (N, 12).

    Missing neighbours point to the atom itself with distance = inf.
    """
    n = len(structure)
    centre, neighbour, _, dist = structure.get_neighbor_list(CUTOFF)
    order = np.lexsort((neighbour, dist, centre))
    centre, neighbour, dist = centre[order], neighbour[order], dist[order]
    start = np.searchsorted(centre, np.arange(n))
    rank = np.arange(len(centre)) - start[centre]
    keep = rank < NEIGHBOURS
    index = np.repeat(np.arange(n)[:, None], NEIGHBOURS, axis=1)
    distance = np.full((n, NEIGHBOURS), np.inf, dtype=np.float32)
    index[centre[keep], rank[keep]] = neighbour[keep]
    distance[centre[keep], rank[keep]] = dist[keep]
    z = np.array([s.specie.Z for s in structure], dtype=np.int64)
    return z, index, distance
