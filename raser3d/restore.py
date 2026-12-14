"""Cross-scene restoration for points and pooled superpoints."""

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .memory import Bank
from .views import Scene

K_M = 16
BETA = 0.7


class Restorer:
    """Keep one normalized key matrix on the selected device across queries."""

    def __init__(self, bank: Bank, device: str, chunk: int):
        self.keys = normalize(bank["keys"].to(device), dim=1, eps=1e-6)
        self.values = bank["values"].to(device)
        self.scenes = bank["scene"].to(device)
        self.origins = bank["origin"].to(device)
        self.device = device
        self.chunk = chunk

    @torch.no_grad()
    def __call__(self, scene: Scene, train_code: int | None) -> Tensor:
        if not len(scene.values):
            return scene.values
        n = len(self.keys)
        excluded = None
        if train_code is not None:
            # Global superpoint resampling can import a value into another scene.
            excluded = (self.scenes == train_code) | (self.origins == train_code)
            n -= int(excluded.sum())
        if n == 0:
            raise ValueError("No cross-scene neighbors available for the query")

        out = torch.empty_like(scene.values)
        for start in range(0, len(out), self.chunk):
            rows = slice(start, start + self.chunk)
            q = normalize(scene.key_rows(rows).to(self.device), dim=1, eps=1e-6)
            sim = q @ self.keys.T
            if excluded is not None:
                sim.masked_fill_(excluded, -torch.inf)
            neighbors = sim.topk(min(K_M, n)).indices
            del sim
            retrieved = normalize(self.values[neighbors].mean(1), dim=1, eps=1e-6)
            raw = normalize(scene.values[rows].to(self.device), dim=1, eps=1e-6)
            result = normalize((1 - BETA) * raw + BETA * retrieved, dim=1, eps=1e-6)
            if not torch.isfinite(result).all():
                raise ValueError("Non-finite restored features")
            out[rows] = result.cpu()
        return out
