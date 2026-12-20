"""Build the example CIFs from symmetry and standard bond lengths (no QMOF data).

Run:  python -m scripts.examples
"""
import numpy as np
from pymatgen.core import Lattice, Structure
from scipy.optimize import least_squares

from mofgap.paths import ROOT

OUT = ROOT / "examples"


def mof5():
    """Fm-3m, a = 25.83 angstrom: Zn4O clusters joined by terephthalate."""
    sites = {
        "Zn": [(0.2935, 0.2065, 0.2065)],
        "O": [(0.25, 0.25, 0.25), (0.2806, 0.2194, 0.1340)],
        "C": [(0.25, 0.25, 0.1113), (0.25, 0.25, 0.0538), (0.2829, 0.2171, 0.0269)],
        "H": [(0.3087, 0.1913, 0.0477)]}
    species = [e for e, xs in sites.items() for _ in xs]
    coords = [x for xs in sites.values() for x in xs]
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(25.83), species, coords)


def zif(metal, a=16.99, bond=1.99):
    """I-43m sodalite framework of a metal and 2-methylimidazolate (ZIF-8, ZIF-67).

    A mirror plane (x = y) cuts the linker in half, so only its position in that
    plane and its tilt are free. They follow from the M-N distance, the
    M-N-C(methyl side) angle and tetrahedral N-M-N angles.
    """
    # Ring in its own plane: u along the mirror axis, v towards the metals.
    ring = {"C2": (0.0, 0.0), "N": (-0.745, 1.115), "C4": (-2.035, 0.675), "CH3": (1.49, 0.0),
            "H4": (-2.87, 1.37), "H1": (1.85, 0.0)}
    across = np.array([1, -1, 0]) / np.sqrt(2)
    metals = np.array([[0.5, 0.25, 0.0], [0.25, 0.5, 0.0]]) * a  # swapped by the mirror

    def place(p):
        u = np.cos(p[2]) * np.array([1, 1, 0]) / np.sqrt(2) + np.sin(p[2]) * np.array([0, 0, 1])
        origin = np.array([p[0], p[0], p[1]])
        return {k: origin + x * u + y * across for k, (x, y) in ring.items()}, u, origin

    def misfit(p):
        at, _, _ = place(p)
        to_metal = metals[0] - at["N"]
        d = np.linalg.norm(to_metal)
        to_c2 = at["C2"] - at["N"]
        angle = np.degrees(np.arccos(to_metal @ to_c2 / d / np.linalg.norm(to_c2)))
        # The two-fold axis of the metal site (along y) maps N onto a second N.
        v = -to_metal
        w = v * [-1, 1, -1]
        nmn = np.degrees(np.arccos(v @ w / d**2))
        return [10 * (d - bond), 0.1 * (angle - 127), 0.1 * (nmn - 109.5)]

    starts = [(x, z, t) for x in (5.5, 6.4, 7.3) for z in (-1.5, 0.0, 1.5)
              for t in np.arange(0, 2 * np.pi, np.pi / 4)]
    best = min((least_squares(misfit, s) for s in starts), key=lambda r: r.cost)
    at, u, origin = place(best.x)
    normal = np.cross(u, across)
    methyl = at["CH3"]
    up = methyl + 0.36 * u + 1.03 * normal  # in the mirror plane
    side = methyl + 0.36 * u - 0.515 * normal + 0.892 * across
    species = [metal, "C", "N", "C", "C", "H", "H", "H"]
    xyz = [metals[0], at["C2"], at["N"], at["C4"], methyl, at["H4"], up, side]
    return Structure.from_spacegroup("I-43m", Lattice.cubic(a), species, np.array(xyz) / a)


def main():
    OUT.mkdir(exist_ok=True)
    for name, s in {"MOF-5": mof5(), "ZIF-8": zif("Zn"), "ZIF-67": zif("Co")}.items():
        s = s.get_primitive_structure()
        s.to(str(OUT / f"{name}.cif"), fmt="cif")
        print(name, s.composition.reduced_formula, len(s), "atoms")


if __name__ == "__main__":
    main()
