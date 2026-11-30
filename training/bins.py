"""Pseudo-mode coverage for image data (a stand-in for the ring's covered_modes).

Real training images are clustered into `n_bins` bins (k-means on a PCA of
downsampled pixels). Generated samples are assigned to the nearest bin and we
compare their bin histogram with the real one.

  covered_bins : bins where generated share >= 0.5 * real share
  bin_entropy  : entropy of generated bin histogram / log(n_bins)  (1 = even)
  bin_tv       : total variation distance between generated and real histograms

These bins are NOT true modes: pixel-space clusters mostly capture coarse
lighting, color and pose. Use the numbers to compare your own runs, not as an
absolute measure of mode coverage.
"""

import math

import torch
import torch.nn.functional as F


def _features(x, pool):
    """x: float images [B,3,H,W] in [-1,1] -> flattened average-pooled pixels."""
    return F.avg_pool2d(x, pool).flatten(1)


class BinCoverage:
    def __init__(self, real_images, n_bins=20, pca_dim=32, pool=4,
                 max_real=10000, iters=30, seed=0, device="cpu"):
        gen = torch.Generator().manual_seed(seed)
        n = real_images.size(0)
        idx = torch.randperm(n, generator=gen)[:max_real]
        x = real_images[idx].cpu()
        if x.dtype == torch.uint8:
            x = x.float() / 127.5 - 1.0
        f = _features(x.float(), pool)                    # fit on the CPU

        mean = f.mean(dim=0, keepdim=True)
        fc = f - mean
        _, _, vh = torch.linalg.svd(fc, full_matrices=False)
        components = vh[:pca_dim].T                       # (d, pca_dim)
        z = fc @ components
        centers = self._kmeans(z, n_bins, iters, gen)

        assign = torch.cdist(z, centers).argmin(dim=1)
        counts = torch.bincount(assign, minlength=n_bins).float()
        p_real = counts / counts.sum()

        self.pool = pool
        self.n_bins = n_bins
        self.device = device
        self.mean = mean.to(device)
        self.components = components.to(device)
        self.centers = centers.to(device)
        self.p_real = p_real.to(device)
        ent = -(p_real[p_real > 0] * p_real[p_real > 0].log()).sum() / math.log(n_bins)
        print(f"[bins] {n_bins} pixel-space bins from {x.size(0)} real images "
              f"(real bin entropy {ent:.3f}, empty bins {(p_real == 0).sum().item()})")

    @staticmethod
    def _kmeans(z, k, iters, gen):
        n = z.size(0)
        chosen = [int(torch.randint(n, (1,), generator=gen))]
        while len(chosen) < k:                            # k-means++ init
            d = torch.cdist(z, z[chosen]).min(dim=1).values.square()
            chosen.append(int(torch.multinomial(d, 1, generator=gen)))
        centers = z[chosen].clone()
        for _ in range(iters):
            labels = torch.cdist(z, centers).argmin(dim=1)
            for c in range(k):
                members = labels == c
                if members.any():
                    centers[c] = z[members].mean(dim=0)
        return centers

    @torch.no_grad()
    def evaluate(self, sample_fn, n=5000, batch_size=500):
        """sample_fn(b) -> float images in [-1,1] on self.device."""
        counts = torch.zeros(self.n_bins, device=self.device)
        done = 0
        while done < n:
            b = min(batch_size, n - done)
            x = sample_fn(b).clamp(-1, 1)
            z = (_features(x, self.pool) - self.mean) @ self.components
            assign = torch.cdist(z, self.centers).argmin(dim=1)
            counts += torch.bincount(assign, minlength=self.n_bins).float()
            done += b
        p = counts / counts.sum()
        valid = self.p_real > 0
        covered = int(((p >= 0.5 * self.p_real) & valid).sum())
        nz = p[p > 0]
        entropy = float(-(nz * nz.log()).sum() / math.log(self.n_bins))
        tv = float(0.5 * (p - self.p_real).abs().sum())
        return {"covered_bins": covered, "bin_entropy": entropy, "bin_tv": tv}
