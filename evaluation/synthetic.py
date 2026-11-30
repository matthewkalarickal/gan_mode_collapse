import math
import torch


@torch.no_grad()
def evaluate_generator(generator, centers, n_samples=10000, latent_dim=2,
                       conditional=False, partitioner=None, device="cpu",
                       batch_size=1024):
    """Evaluate mode coverage and simple within-mode spread on the ring data."""
    fake_chunks = []
    remaining = n_samples
    while remaining > 0:
        current = min(batch_size, remaining)
        z = torch.randn(current, latent_dim, device=device)
        if conditional:
            y = partitioner.sample_labels(current)
            fake = generator(z, y)
        else:
            fake = generator(z)
        fake_chunks.append(fake)
        remaining -= current
    fake = torch.cat(fake_chunks, dim=0)

    centers = centers.to(device)
    distances = torch.cdist(fake, centers)
    nearest_distance, nearest = distances.min(dim=1)
    counts = torch.bincount(nearest, minlength=centers.size(0))
    proportions = counts.float() / counts.sum().clamp_min(1)
    nonzero = proportions > 0
    entropy = -(proportions[nonzero] * proportions[nonzero].log()).sum().item()
    normalized_entropy = entropy / math.log(centers.size(0))

    within_mode_spreads = []
    for mode in range(centers.size(0)):
        pts = fake[nearest == mode]
        if pts.size(0) > 1:
            within_mode_spreads.append(
                torch.linalg.norm(pts - centers[mode], dim=1).mean().item()
            )

    return {
        "covered_modes": int((counts > 0).sum().item()),
        "mode_counts": counts.cpu().tolist(),
        "mode_proportions": proportions.cpu().tolist(),
        "mode_entropy": entropy,
        "normalized_mode_entropy": normalized_entropy,
        "mean_within_mode_distance": (
            sum(within_mode_spreads) / len(within_mode_spreads)
            if within_mode_spreads else float("nan")
        ),
        "mean_nearest_center_distance": nearest_distance.mean().item(),
    }
