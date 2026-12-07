"""Dynamic partitioning for DynGAN (Luo & Yang, TPAMI 2024).

Implements, per update():
  1. score every real example with the discriminator (Eq. 6-7), optionally
     smoothed over time (lambda) and conditioned on the current partition id;
  2. declare mode collapse if |M|/|X| > tolerance (tau), M = {D(x) > 1/(1+delta)};
  3. Eq. (8): extend the partition. Each selected partition Pi_k is split into
     a covered part (Pi_k ∩ M^c, keeps id k) and a collapsed part (Pi_k ∩ M,
     gets a new id);
  4. Eq. (9): adaptive re-partitioning. Weighted K-means over ALL of X in
     discriminator feature space, initialised from the extended partition, with
         w(x, k) = D(x) if x currently in partition k else 1
     and cost w(x, k) * ||f(x) - mu_k||. Covered samples (low D) are "sticky";
     collapsed samples (D > 1/(1+delta)) move freely.

Notes / deviations from the paper:
  * Which partitions get split when K_max would be exceeded is a heuristic
    (largest collapsed subsets first); the paper only states a K_max bound.
  * The temporal smoothing (lambda) is an EMA of per-sample D(x). The paper's
    exact stabilisation tricks are in its Appendix A, which is not reproduced here.
  * If re-partitioning would leave a partition smaller than min_cluster_size,
    the Eq. (8) partition is kept instead.
"""

import torch


def _standardize(features, eps=1e-6):
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
    return (features - mean) / std


def adaptive_repartition(features, labels, probs, num_clusters, iterations=50,
                         normalize=True):
    """Eq. (9): weighted K-means initialised from `labels`.

    features: (N, d) discriminator features f(x)
    labels:   (N,) extended partition from Eq. (8), values in [0, num_clusters)
    probs:    (N,) D(x) in [0, 1]
    Returns the refined labels (N,). Clusters may become empty; callers compact.
    """
    f = _standardize(features) if normalize and features.size(0) > 1 else features
    n, d = f.shape
    idx = torch.arange(n, device=f.device)
    labels = labels.clone()

    for _ in range(iterations):
        counts = torch.bincount(labels, minlength=num_clusters)
        centers = torch.zeros(num_clusters, d, device=f.device, dtype=f.dtype)
        centers.index_add_(0, labels, f)
        centers = centers / counts.clamp_min(1).unsqueeze(1).to(f.dtype)

        dist = torch.cdist(f, centers)
        weights = torch.ones_like(dist)
        weights[idx, labels] = probs.to(dist.dtype)      # w(x,k)=D(x) if x in Pi_k
        cost = weights * dist
        cost[:, counts == 0] = float("inf")              # empty clusters have no center

        new_labels = cost.argmin(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
    return labels


class DynamicPartitioner:
    def __init__(self, n_samples, delta=0.1, tolerance=0.1,
                 max_partitions=8, min_cluster_size=32,
                 kmeans_iterations=50, feature_normalize=True,
                 smoothing=0.9, condition_discriminator=False,
                 adaptive=True, device="cpu"):
        """
        tolerance:  tau in the paper (default 0.1; your old default was 0.15).
        smoothing:  lambda; EMA weight on previous D(x). 0 disables smoothing.
        condition_discriminator: if True, call D(x, y, return_features=True)
            with the current partition ids y (paper's D_phi(x, y)); otherwise
            D(x, return_features=True).
        adaptive:   False skips Eq. (9) (the paper's "DynGAN-" ablation).
        """
        self.delta = float(delta)
        self.tolerance = float(tolerance)
        self.max_partitions = int(max_partitions)
        self.min_cluster_size = int(min_cluster_size)
        self.iterations = int(kmeans_iterations)
        self.feature_normalize = bool(feature_normalize)
        self.smoothing = float(smoothing)
        self.condition_discriminator = bool(condition_discriminator)
        self.adaptive = bool(adaptive)

        self.labels = torch.zeros(n_samples, dtype=torch.long, device=device)
        self.num_partitions = 1
        self.last_collapse_mask = torch.zeros(n_samples, dtype=torch.bool, device=device)
        self._ema_probs = None

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def _get_scores_and_features(self, discriminator, real_data, batch_size=1000):
        """Scores every real sample. real_data may be on any device and may be
        uint8 images in [0, 255] (converted to [-1, 1] here)."""
        dev = next(discriminator.parameters()).device
        out_dev = self.labels.device
        was_training = discriminator.training
        discriminator.eval()                      # no dropout / batch-stat noise
        try:
            score_chunks, feature_chunks = [], []
            for start in range(0, real_data.size(0), batch_size):
                batch = real_data[start:start + batch_size].to(dev, non_blocking=True)
                if batch.dtype == torch.uint8:
                    batch = batch.float() / 127.5 - 1.0
                if self.condition_discriminator:
                    y = self.labels[start:start + batch_size].to(dev)
                    logits, features = discriminator(batch, y, return_features=True)
                else:
                    logits, features = discriminator(batch, return_features=True)
                score_chunks.append(torch.sigmoid(logits.flatten()).to(out_dev))
                feature_chunks.append(features.flatten(1).to(out_dev))
        finally:
            discriminator.train(was_training)
        return torch.cat(score_chunks), torch.cat(feature_chunks)

    @torch.no_grad()
    def observe(self, discriminator, real_data):
        """Score X and fold it into the EMA of D(x). Can be called every epoch
        to smooth the collapse statistics; update() calls it once itself."""
        probs, features = self._get_scores_and_features(discriminator, real_data)
        if self._ema_probs is None or self.smoothing <= 0.0:
            self._ema_probs = probs
        else:
            self._ema_probs = self.smoothing * self._ema_probs + (1 - self.smoothing) * probs
        return self._ema_probs, features

    # ------------------------------------------------------------------- update
    @torch.no_grad()
    def update(self, discriminator, real_data):
        if real_data.size(0) != self.labels.numel():
            raise ValueError(
                "real_data must be in the same fixed order and have the same "
                "number of examples used to initialize the partitioner."
            )

        probs, features = self.observe(discriminator, real_data)
        threshold = 1.0 / (1.0 + self.delta)
        collapsed = probs > threshold
        self.last_collapse_mask = collapsed
        collapse_score = collapsed.float().mean().item()

        # Show whether the fixed DynGAN cutoff is simply too strict for the
        # discriminator's current score range. This is diagnostic only: the
        # actual split below still uses the configured paper-style threshold.
        candidate_thresholds = sorted(set((0.50, 0.60, 0.70, 0.80, 0.90, threshold)))
        candidate_splits = []
        for candidate in candidate_thresholds:
            candidate_mask = probs > candidate
            n_collapsed = int(candidate_mask.sum().item())
            n_covered = probs.numel() - n_collapsed
            can_split = (
                n_collapsed >= self.min_cluster_size
                and n_covered >= self.min_cluster_size
                and n_collapsed / max(1, probs.numel()) > self.tolerance
            )
            candidate_splits.append({
                "threshold": float(candidate),
                "collapsed": n_collapsed,
                "covered": n_covered,
                "can_split": can_split,
            })

        info = {
            "updated": False,
            "collapse_score": collapse_score,
            "threshold": threshold,
            "num_collapsed": int(collapsed.sum().item()),
            "num_partitions": self.num_partitions,
            "partition_sizes": self.partition_sizes(),
            "d_real_mean": probs.mean().item(),
            "d_real_median": probs.median().item(),
            "d_real_p90": torch.quantile(probs, 0.90).item(),
            "d_real_p95": torch.quantile(probs, 0.95).item(),
            "d_real_max": probs.max().item(),
            "fraction_above_080": (probs > 0.80).float().mean().item(),
            "fraction_above_090": (probs > 0.90).float().mean().item(),
            "candidate_splits": candidate_splits,
        }

        if collapse_score <= self.tolerance:
            info["reason"] = "collapse score below tolerance"
            return info
        if info["num_collapsed"] < self.min_cluster_size:
            info["reason"] = "too few collapsed samples to split safely"
            return info
        budget = self.max_partitions - self.num_partitions
        if budget <= 0:
            info["reason"] = "maximum partition count reached"
            return info

        # ---- Eq. (8): extend partition into covered / collapsed parts --------
        old_labels = self.labels.clone()
        K = self.num_partitions
        candidates = []
        for k in range(K):
            in_k = old_labels == k
            n_collapsed = int((in_k & collapsed).sum())
            n_covered = int((in_k & ~collapsed).sum())
            # Both children must be populated; a fully collapsed partition
            # stays as is (training on it is what fixes the collapse).
            if n_collapsed >= self.min_cluster_size and n_covered >= self.min_cluster_size:
                candidates.append((n_collapsed, k))
        if not candidates:
            info["reason"] = "no partition has both populated covered and collapsed parts"
            return info

        candidates.sort(reverse=True)                 # most collapsed samples first
        chosen = [k for _, k in candidates[:budget]]  # respect K_max
        extended = old_labels.clone()
        for j, k in enumerate(chosen):
            extended[(old_labels == k) & collapsed] = K + j
        K_ext = K + len(chosen)

        # ---- Eq. (9): adaptive re-partitioning over all of X -----------------
        refined_used = False
        new_labels = extended
        if self.adaptive:
            refined = adaptive_repartition(
                features, extended, probs, K_ext,
                iterations=self.iterations, normalize=self.feature_normalize,
            )
            counts = torch.bincount(refined, minlength=K_ext)
            nonempty = counts[counts > 0]
            if int(nonempty.min()) >= self.min_cluster_size:
                new_labels = refined
                refined_used = True
            else:
                info["repartition_rejected"] = "would create a partition below min_cluster_size"

        # ---- compact ids to 0..K-1 ------------------------------------------
        unique, compact = torch.unique(new_labels, sorted=True, return_inverse=True)
        # parents[i] = id (in the OLD numbering) whose label embedding new id i
        # should inherit. Covered parts keep their old id; collapsed children
        # inherit from the partition they were split from.
        parents_ext = list(range(K)) + list(chosen)
        parents = [parents_ext[int(e)] for e in unique.tolist()]
        self.labels = compact
        self.num_partitions = int(unique.numel())
        self._ema_probs = None   # D changes with the new conditions; restart smoothing

        info.update({
            "updated": bool(self.num_partitions != K or (compact != old_labels).any()),
            "num_partitions": self.num_partitions,
            "partition_sizes": self.partition_sizes(),
            "split_partitions": chosen,
            "parents": parents,
            "moved_by_repartition": int((new_labels != extended).sum()),
            "adaptive_repartition_applied": refined_used,
            "reason": "extended partition (Eq. 8)"
                      + (" and re-partitioned adaptively (Eq. 9)" if refined_used else ""),
        })
        return info

    # ------------------------------------------------------------------ helpers
    def partition_sizes(self):
        return torch.bincount(self.labels, minlength=self.num_partitions).cpu().tolist()

    def sample_labels(self, batch_size):
        """y ~ Cat(alpha), alpha_k = |Pi_k| / |X|."""
        counts = torch.bincount(self.labels, minlength=self.num_partitions).float()
        probs = counts / counts.sum().clamp_min(1.0)
        return torch.multinomial(probs, batch_size, replacement=True)
