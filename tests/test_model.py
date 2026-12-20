import numpy as np
import pytest
import torch

from mofgap.dataset import GraphStore
from mofgap.graph import build_graph, read_any_cif
from mofgap.model import CrystalGraphNet
from mofgap.paths import ROOT
from mofgap.predictor import Predictor

NAMES = ["MOF-5", "ZIF-8", "ZIF-67"]


@pytest.fixture(scope="module")
def structures():
    return [read_any_cif((ROOT / "examples" / f"{n}.cif").read_text(encoding="utf-8"))
            for n in NAMES]


def test_batching_does_not_mix_crystals(structures, tmp_path):
    z, index, distance = zip(*map(build_graph, structures))
    n = len(z)
    np.savez(tmp_path / "g.npz", ids=np.arange(n), groups=np.arange(n), features=np.zeros((n, 1)),
             bandgap=np.zeros(n), z=np.concatenate(z), index=np.concatenate(index),
             distance=np.concatenate(distance), offset=np.cumsum([0, *map(len, z)]))
    store = GraphStore(path=tmp_path / "g.npz")
    torch.manual_seed(0)
    net = CrystalGraphNet().eval()
    with torch.no_grad():
        together = net(*store.batch(torch.tensor([2, 0, 1])))
        alone = torch.cat([net(*store.batch(torch.tensor([i]))) for i in (2, 0, 1)])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=0)


def test_released_model(structures):
    model = Predictor()
    for s, dft in zip(structures, (3.55, 4.38, 1.13)):  # PBE values in QMOF
        p = model.predict(s)
        assert p.low <= p.gap <= p.high
        assert p.gap == pytest.approx(dft, abs=0.4)
        assert not p.rare_elements
        tight = model.predict(s, relaxed=True)
        assert tight.high - tight.low < p.high - p.low


def test_unusual_elements_are_reported(structures):
    s = structures[1].copy()
    s.replace_species({"Zn": "Pu"})
    assert "Pu" in Predictor().predict(s).rare_elements
