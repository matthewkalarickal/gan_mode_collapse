"""Precision, recall, density and coverage from k-NN balls in a feature space.

  precision : fraction of generated samples inside ANY real sample's k-NN ball
              (Kynkaanniemi et al., 2019)
  recall    : fraction of real samples inside ANY generated sample's k-NN ball
              (Kynkaanniemi et al., 2019)
  density   : how many real k-NN balls contain each generated sample, averaged
              and divided by k (Naeem et al., 2020; can exceed 1)
  coverage  : fraction of real samples whose own k-NN ball contains at least
              one generated sample (Naeem et al., 2020)

The pairing-regularization paper reports precision, recall and coverage, and
argues that coverage is the one sensitive to many-to-one collapse.

Features: raw 2-D points for the ring; Inception pool features for images.
"""

import torch


@torch.no_grad()
def _knn_radii(feats, k, chunk):
    """Distance from each point to its k-th nearest neighbour (self excluded)."""
    n = feats.size(0)
    radii = torch.empty(n, device=feats.device)
    kk = min(k + 1, n)                        # +1 because the nearest point is itself
    for s in range(0, n, chunk):
        d = torch.cdist(feats[s:s + chunk], feats)
        radii[s:s + chunk] = d.topk(kk, dim=1, largest=False).values[:, -1]
    return radii


@torch.no_grad()
def compute_prdc(real, fake, k=5, chunk=2048):
    """real: (N, d), fake: (M, d) tensors on the same device."""
    real, fake = real.float(), fake.float()
    n, m = real.size(0), fake.size(0)
    real_r = _knn_radii(real, k, chunk)
    fake_r = _knn_radii(fake, k, chunk)

    prec_hits = 0.0
    dens_sum = 0.0
    for s in range(0, m, chunk):
        d = torch.cdist(fake[s:s + chunk], real)               # (c, N)
        inside = d <= real_r.unsqueeze(0)                      # fake j in ball of real i
        prec_hits += inside.any(dim=1).sum().item()
        dens_sum += inside.sum().item()

    rec_hits = 0.0
    cov_hits = 0.0
    for s in range(0, n, chunk):
        d = torch.cdist(real[s:s + chunk], fake)               # (c, M)
        rec_hits += (d <= fake_r.unsqueeze(0)).any(dim=1).sum().item()   # real i in a fake ball
        cov_hits += (d.min(dim=1).values <= real_r[s:s + chunk]).sum().item()  # fake in real i's ball

    return {
        "precision": prec_hits / m,
        "recall": rec_hits / n,
        "density": dens_sum / (k * m),
        "coverage": cov_hits / n,
    }
