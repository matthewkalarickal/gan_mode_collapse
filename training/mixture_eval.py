"""Mode metrics for 2-D Gaussian mixtures (ring and grid).

Definitions follow the DynGAN paper's synthetic evaluation:
  * a generated sample is HIGH QUALITY if it lies within `n_std` standard
    deviations (default 3) of its nearest Gaussian center;
  * a mode is COVERED if it receives at least `min_count` high-quality samples
    (default 1, the lenient convention; raise it for a stricter count).

Returned keys match the CSV columns:
  covered_modes             number of covered modes
  high_quality              fraction of generated samples that are high quality
  normalized_mode_entropy   entropy of the high-quality samples' mode histogram / log(K)
  mean_within_mode_distance mean distance of high-quality samples to their center
"""

import math

import torch


@torch.no_grad()
def evaluate_mixture(sample_fn, centers, std, n_samples=10000, batch_size=1000,
                     n_std=3.0, min_count=1):
    """sample_fn(b) -> float tensor [b, 2] of generated points."""
    chunks, done = [], 0
    while done < n_samples:
        b = min(batch_size, n_samples - done)
        chunks.append(sample_fn(b))
        done += b
    x = torch.cat(chunks)
    centers = centers.to(x.device).float()
    k = centers.size(0)

    dmin, assign = torch.cdist(x, centers).min(dim=1)
    hq = dmin <= n_std * std
    counts = torch.bincount(assign[hq], minlength=k).float()
    total = counts.sum()

    if total > 0:
        p = counts / total
        nz = p[p > 0]
        entropy = float(-(nz * nz.log()).sum() / math.log(k))
        within = float(dmin[hq].mean())
    else:
        entropy, within = 0.0, float("nan")

    return {
        "covered_modes": int((counts >= min_count).sum()),
        "high_quality": float(hq.float().mean()),
        "normalized_mode_entropy": entropy,
        "mean_within_mode_distance": within,
    }
