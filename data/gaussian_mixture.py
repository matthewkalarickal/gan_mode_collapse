import math
import torch

def make_ring_centers(n_modes=8, radius=2.0, device="cpu"):
    angles = torch.arange(n_modes, dtype=torch.float32, device=device)
    angles = 2 * math.pi * angles / n_modes
    return torch.stack((radius * torch.cos(angles),
                        radius * torch.sin(angles)), dim=1)

class GaussianRing:
    def __init__(self, n=12000, n_modes=8, radius=2.0, std=0.08, device="cpu"):
        self.centers = make_ring_centers(n_modes, radius, device)
        ids = torch.randint(0, n_modes, (n,), device=device)
        self.points = self.centers[ids] + std * torch.randn(n, 2, device=device)

    def sample(self, batch_size):
        idx = torch.randint(0, len(self.points), (batch_size,), device=self.points.device)
        return self.points[idx]

    def all(self):
        return self.points
