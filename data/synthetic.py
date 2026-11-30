"""Synthetic 2-D Gaussian mixtures used in the DynGAN and pairing papers.

GaussianRing : K modes equally spaced on a circle (default 8, radius 2, std 0.08)
GaussianGrid : grid_size x grid_size modes on a uniform grid. Defaults follow the
               25-mode 2D-Grid benchmark (VEEGAN / DynGAN): means in
               {-4, -2, 0, 2, 4}^2 and std 0.05.

Both expose:
    .points   float tensor [N, 2]      (fixed order; the partitioner relies on it)
    .centers  float tensor [K, 2]
    .std      float
    .all(), .sample(n)
Points are drawn with the global torch RNG, so call torch.manual_seed first.
"""

import math

import torch


class _GaussianMixture:
    def __init__(self, centers, n, std):
        self.centers = centers.float()
        self.std = float(std)
        k = self.centers.size(0)
        self.assignments = torch.randint(k, (n,))
        self.points = self.centers[self.assignments] + self.std * torch.randn(n, 2)

    def __len__(self):
        return self.points.size(0)

    def all(self):
        return self.points

    def sample(self, n):
        idx = torch.randint(self.points.size(0), (n,))
        return self.points[idx]


class GaussianRing(_GaussianMixture):
    def __init__(self, n=12000, n_modes=8, radius=2.0, std=0.08):
        angles = 2.0 * math.pi * torch.arange(n_modes).float() / n_modes
        centers = radius * torch.stack([angles.cos(), angles.sin()], dim=1)
        super().__init__(centers, n, std)


class GaussianGrid(_GaussianMixture):
    def __init__(self, n=25000, grid_size=5, spacing=2.0, std=0.05):
        coords = (torch.arange(grid_size).float() - (grid_size - 1) / 2.0) * spacing
        xx, yy = torch.meshgrid(coords, coords, indexing="ij")
        centers = torch.stack([xx.flatten(), yy.flatten()], dim=1)
        super().__init__(centers, n, std)
