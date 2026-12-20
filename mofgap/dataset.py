"""All graphs in flat arrays, small enough to live on the GPU."""
import numpy as np
import torch

from .paths import PROCESSED


class GraphStore:
    def __init__(self, device="cpu", path=None):
        a = np.load(path or PROCESSED / "graphs.npz", allow_pickle=False)
        self.ids, self.groups = a["ids"], a["groups"]
        self.features, self.target = a["features"], a["bandgap"]
        self.device = device
        put = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        self.z, self.index, self.distance = put(a["z"]), put(a["index"]), put(a["distance"])
        self.offset = put(a["offset"])  # crystal i owns atoms offset[i]:offset[i + 1]
        self.y = put(self.target.astype(np.float32))

    def __len__(self):
        return len(self.ids)

    def batch(self, crystals: torch.Tensor):
        start, stop = self.offset[crystals], self.offset[crystals + 1]
        size = stop - start
        first = torch.cumsum(size, 0) - size  # first atom of each crystal in the batch
        crystal = torch.repeat_interleave(torch.arange(len(crystals), device=self.device), size)
        shift = (start - first)[crystal]
        atoms = torch.arange(len(crystal), device=self.device) + shift
        # Stored neighbour indices are local to their crystal.
        index = self.index[atoms].long() + first[crystal][:, None]
        return self.z[atoms].long(), index, self.distance[atoms], crystal, len(crystals)
