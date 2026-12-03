"""FID plus precision / recall / density / coverage on Inception features.

    pip install pytorch-fid scipy

The Inception weights are downloaded on first use (needs internet). If
pytorch-fid is missing, the evaluator disables itself and returns NaNs so that
training still runs. Numbers from this module are comparable between your own
runs; they are NOT directly comparable to values reported with other
resolutions, sample counts or implementations.

FID is computed against every reference set (e.g. "train", "val"). Precision,
recall, density and coverage use the "train" reference features.
"""

import numpy as np
import torch

PRDC_KEYS = ("precision", "recall", "density", "coverage")


def _frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Compute FID without relying on pytorch-fid's old scipy sqrtm call."""
    from scipy import linalg

    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError("FID reference and generated statistics have different shapes")

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(
                f"FID covariance square root has imaginary part "
                f"{np.max(np.abs(covmean.imag))}"
            )
        covmean = covmean.real

    return float(
        diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2)
        - 2 * np.trace(covmean)
    )


class FIDEvaluator:
    def __init__(self, device, real_sets, n_real=10000, seed=0, prdc_k=5):
        """real_sets: dict name -> uint8 tensor [N,3,H,W] (e.g. train/val)."""
        self.names = list(real_sets.keys())
        self.prdc_k = prdc_k
        self.available = False
        try:
            from pytorch_fid.inception import InceptionV3
        except ImportError:
            print("[fid] pytorch-fid not installed -> FID/PRDC disabled "
                  "(pip install pytorch-fid scipy)")
            return
        self.device = device
        self._frechet = _frechet_distance
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

        gen = torch.Generator().manual_seed(seed)
        self.real_stats = {}
        self.real_feats = {}
        for name, images in real_sets.items():
            n = min(n_real, images.size(0))
            idx = torch.randperm(images.size(0), generator=gen)[:n]
            chunks = []
            for i in range(0, n, 250):
                batch = images[idx[i:i + 250]].to(device).float() / 127.5 - 1.0
                chunks.append(self._activations(batch))
            act = np.concatenate(chunks, axis=0)
            self.real_stats[name] = (act.mean(axis=0), np.cov(act, rowvar=False))
            self.real_feats[name] = act.astype(np.float32)
            print(f"[fid] reference stats '{name}' from {n} images")
        self.available = True

    @torch.no_grad()
    def _activations(self, x):
        """x: float images in [-1, 1] on self.device -> (B, 2048) numpy."""
        x = (x.clamp(-1, 1) + 1.0) / 2.0          # pytorch-fid expects [0, 1]
        feats = self.model(x)[0]
        return feats.squeeze(-1).squeeze(-1).cpu().double().numpy()

    @torch.no_grad()
    def evaluate(self, sample_fn, n=10000, batch_size=250):
        """sample_fn(b) -> float images in [-1, 1] on self.device.
        Returns fid_<name> for each reference set and the four PRDC metrics."""
        if not self.available:
            out = {f"fid_{name}": float("nan") for name in self.names}
            out.update({f"prdc_{k}": float("nan") for k in PRDC_KEYS})
            return out
        chunks, done = [], 0
        while done < n:
            b = min(batch_size, n - done)
            chunks.append(self._activations(sample_fn(b)))
            done += b
        act = np.concatenate(chunks, axis=0)
        mu, sigma = act.mean(axis=0), np.cov(act, rowvar=False)
        out = {
            f"fid_{name}": float(self._frechet(mu, sigma, mu_r, sigma_r))
            for name, (mu_r, sigma_r) in self.real_stats.items()
        }

        from training.prdc import compute_prdc
        ref = "train" if "train" in self.real_feats else self.names[0]
        real_t = torch.from_numpy(self.real_feats[ref]).to(self.device)
        fake_t = torch.from_numpy(act.astype(np.float32)).to(self.device)
        prdc = compute_prdc(real_t, fake_t, k=self.prdc_k)
        out.update({f"prdc_{k}": v for k, v in prdc.items()})
        return out
