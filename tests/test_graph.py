import numpy as np
import pytest
import torch
from pymatgen.core import Lattice, Structure

from mofgap.graph import CUTOFF, NEIGHBOURS, build_graph, read_any_cif, read_qmof_cif
from mofgap.model import CrystalGraphNet
from mofgap.splits import split


@pytest.fixture
def crystal():
    rng = np.random.default_rng(1)
    return Structure(Lattice.from_parameters(7, 8, 9, 80, 95, 100),
                     ["Zn", "O", "O", "C", "C", "N", "H", "H"], rng.random((8, 3)))


def brute_force(s):
    """Nearest periodic distances computed directly from all images."""
    shifts = np.array(np.meshgrid(*[range(-3, 4)] * 3)).reshape(3, -1).T @ s.lattice.matrix
    x = s.cart_coords
    d = np.linalg.norm(x[None, :, None] + shifts[None, None] - x[:, None, None], axis=-1)
    d = np.sort(d.reshape(len(s), -1), axis=1)
    return d[:, 1:NEIGHBOURS + 1]  # drop the atom itself


def test_neighbours_match_brute_force(crystal):
    _, index, distance = build_graph(crystal)
    expected = brute_force(crystal)
    assert expected.max() < CUTOFF
    np.testing.assert_allclose(np.sort(distance, axis=1), expected, atol=1e-4)
    assert index.max() < len(crystal)


def test_both_cif_readers_agree(crystal):
    text = crystal.to(fmt="cif")
    lattice, species, coords = read_qmof_cif(text)
    a = build_graph(Structure(lattice, species, coords))
    b = build_graph(read_any_cif(text))
    np.testing.assert_allclose(np.sort(a[2], axis=None), np.sort(b[2], axis=None), atol=1e-3)


def run(model, s):
    z, index, distance = (torch.as_tensor(v) for v in build_graph(s))
    with torch.no_grad():
        return model(z, index, distance, torch.zeros(len(z), dtype=torch.long), 1).item()


def test_prediction_ignores_cell_choice_and_position(crystal):
    torch.manual_seed(0)
    model = CrystalGraphNet().eval()
    reference = run(model, crystal)
    assert run(model, crystal * (2, 1, 1)) == pytest.approx(reference, abs=1e-3)
    moved = crystal.copy()
    moved.translate_sites(range(len(moved)), [0.3, 0.1, 0.7])
    assert run(model, moved) == pytest.approx(reference, abs=1e-3)


def test_splits_do_not_overlap():
    groups = np.repeat([f"f{i}" for i in range(300)], np.arange(300) % 5 + 1)
    for scheme in ("random", "composition"):
        parts = split(groups, scheme)
        assert sorted(np.concatenate(parts)) == list(range(len(groups)))
    names = [set(groups[p]) for p in parts]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
