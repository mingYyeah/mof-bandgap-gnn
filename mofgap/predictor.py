"""The released model: an ensemble of three networks with a calibrated error bar."""
from dataclasses import dataclass, field

import numpy as np
import torch

from .graph import build_graph
from .model import CrystalGraphNet
from .paths import ROOT

WEIGHTS = ROOT / "models" / "ensemble.pt"
RARE = 50  # an element seen in fewer training crystals than this triggers a warning


@dataclass
class Prediction:
    gap: float
    low: float  # 80% interval
    high: float
    rare_elements: dict = field(default_factory=dict)  # symbol -> number of training crystals


def half_width(spread, edges, widths):
    """Error bar that grows with the disagreement between the networks."""
    return np.asarray(widths)[np.searchsorted(edges, spread)]


class Predictor:
    def __init__(self, path=WEIGHTS):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        self.members = []
        for m in saved["members"]:
            net = CrystalGraphNet()
            net.load_state_dict(m["model"])
            self.members.append((net.eval(), m["mean"], m["std"]))
        self.edges, self.widths = saved["edges"], saved["widths"]
        self.widen = saved["widen"]
        self.element_counts = saved["element_counts"]

    @torch.no_grad()
    def predict(self, structure, relaxed=False) -> Prediction:
        """relaxed: the geometry comes from a DFT optimisation, like the training data."""
        z, index, distance = map(torch.as_tensor, build_graph(structure))
        crystal = torch.zeros(len(z), dtype=torch.long)
        out = [float(net(z, index, distance, crystal, 1)) * std + mean
               for net, mean, std in self.members]
        gap, width = np.mean(out), half_width(np.std(out), self.edges, self.widths)
        if not relaxed:
            width = width * self.widen
        counts = {e.symbol: self.element_counts.get(e.Z, 0) for e in structure.elements}
        # A band gap cannot be negative; the network does not know that.
        return Prediction(*(max(0.0, float(v)) for v in (gap, gap - width, gap + width)),
                          {k: n for k, n in counts.items() if n < RARE})
