"""Crystal graph convolutional network, after Xie & Grossman, PRL 120, 145301 (2018)."""
import torch
from torch import nn

from .elements import one_hot_table
from .graph import CUTOFF


class Convolution(nn.Module):
    """Each atom collects gated messages from its 12 nearest neighbours."""

    def __init__(self, width, edge_width):
        super().__init__()
        self.message = nn.Linear(2 * width + edge_width, 2 * width)
        self.norm_message = nn.BatchNorm1d(2 * width)
        self.norm_out = nn.BatchNorm1d(width)

    def forward(self, x, index, edge, mask):
        n, k = index.shape
        pair = torch.cat([x[:, None].expand(-1, k, -1), x[index], edge], dim=-1)
        h = self.norm_message(self.message(pair).flatten(0, 1)).view(n, k, -1)
        gate, value = h.chunk(2, dim=-1)
        total = (torch.sigmoid(gate) * nn.functional.softplus(value) * mask[..., None]).sum(1)
        return nn.functional.softplus(x + self.norm_out(total))


class CrystalGraphNet(nn.Module):
    def __init__(self, width=128, layers=4, edge_width=41, dropout=0.1):
        super().__init__()
        self.register_buffer("elements", torch.from_numpy(one_hot_table()))
        self.register_buffer("centres", torch.linspace(0, CUTOFF, edge_width))
        self.embed = nn.Linear(self.elements.shape[1], width)
        self.convolutions = nn.ModuleList(
            Convolution(width, edge_width) for _ in range(layers))
        # Mean pooling describes the whole crystal; max pooling lets a single
        # site decide, as band edges are often localised on a few atoms.
        self.head = nn.Sequential(
            nn.Linear(2 * width, width), nn.Softplus(), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, z, index, distance, crystal, n_crystals):
        mask = torch.isfinite(distance)
        step = self.centres[1] - self.centres[0]
        d = torch.where(mask, distance, torch.zeros_like(distance))
        edge = torch.exp(-((d[..., None] - self.centres) / step) ** 2)
        x = self.embed(self.elements[z])
        for conv in self.convolutions:
            x = conv(x, index, edge, mask)
        count = torch.bincount(crystal, minlength=n_crystals)[:, None]
        mean = x.new_zeros(n_crystals, x.shape[1]).index_add_(0, crystal, x) / count
        peak = x.new_zeros(n_crystals, x.shape[1]).scatter_reduce_(
            0, crystal[:, None].expand_as(x), x, "amax", include_self=False)
        return self.head(torch.cat([mean, peak], dim=1)).squeeze(1)
