import copy
import csv
import os

import torch

from models.networks import build_networks, remap_label_embeddings
from training.losses import (
    discriminator_logistic_loss,
    generator_logistic_loss,
    r1_penalty,
    pairing_loss,
)
from training.mixture_eval import evaluate_mixture
from training.partitioner import DynamicPartitioner
from training.prdc import compute_prdc

NAN = float("nan")


def to_float(x):
    """uint8 images [0,255] -> float [-1,1]; float data (ring points) unchanged."""
    if x.dtype == torch.uint8:
        return x.float() / 127.5 - 1.0
    return x


def set_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def _device_from_config(config):
    requested = config.device
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    elif requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "mps" if (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ) else "cpu"
    elif requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        requested = "cpu"
    return torch.device(requested)


def _sample_generator_labels(partitioner, batch_size, device, same_label=False):
    if same_label:
        chosen = partitioner.sample_labels(1).item()
        return torch.full((batch_size,), chosen, dtype=torch.long, device=device)
    return partitioner.sample_labels(batch_size).to(device)


@torch.no_grad()
def _update_ema(g_ema, G, decay):
    for p_ema, p in zip(g_ema.parameters(), G.parameters()):
        p_ema.lerp_(p, 1.0 - decay)


def _apply_partition_remap(parents, G, G_ema, D, opt_G, opt_D):
    """New partition ids inherit their parent's label embeddings. Adam moments
    for the remapped embeddings are stale, so they are dropped."""
    modules = [G, D] + ([G_ema] if G_ema is not G else [])
    for module in modules:
        remap_label_embeddings(module, parents)
    opt_G.state.pop(G.embedding.weight, None)
    opt_D.state.pop(D.embedding.weight, None)


@torch.no_grad()
def _save_sample_grid(g_eval, partitioner, fixed_z, path, conditional, device):
    """Conditional: one row per partition, same z across rows. Else 8x8 grid."""
    from torchvision.utils import save_image
    if conditional:
        if partitioner.num_partitions == 1:
            y = torch.zeros(fixed_z.size(0), dtype=torch.long, device=device)
            imgs = g_eval(fixed_z, y)
        else:
            z = fixed_z[:8]
            rows = []
            for k in range(partitioner.num_partitions):
                y = torch.full((z.size(0),), k, dtype=torch.long, device=device)
                rows.append(g_eval(z, y))
            imgs = torch.cat(rows)
    else:
        imgs = g_eval(fixed_z)
    save_image(imgs, path, nrow=8, normalize=True, value_range=(-1, 1))


def _save_checkpoint(path, model_name, config, G, G_ema, D, P, partitioner, step):
    torch.save({
        "model_name": model_name,
        "step": step,
        "G": G.state_dict(),
        "G_ema": G_ema.state_dict(),
        "D": D.state_dict(),
        "P": P.state_dict() if P is not None else None,
        "partition_labels": partitioner.labels.cpu() if partitioner else None,
        "num_partitions": partitioner.num_partitions if partitioner else 1,
        "config": vars(config),
    }, path)


def train(config, model_name, train_set, val_set=None):
    device = _device_from_config(config)
    is_image = config.dataset == "ffhq"
    conditional = model_name in ("dyngan", "combined")
    use_pairing = model_name in ("pairing", "combined")
    os.makedirs(config.output_dir, exist_ok=True)

    G, D, P = build_networks(config, conditional, use_pairing)
    G, D = G.to(device), D.to(device)
    if P is not None:
        P = P.to(device)
    if config.use_ema:
        G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    else:
        G_ema = G                                   # evaluate the live generator
    g_eval = G_ema

    opt_G = torch.optim.Adam(G.parameters(), lr=config.lr_g, betas=config.betas)
    opt_D = torch.optim.Adam(D.parameters(), lr=config.lr_d, betas=config.betas)
    opt_P = (
        torch.optim.Adam(P.parameters(), lr=config.lr_pair, betas=config.betas)
        if use_pairing else None
    )

    all_real = train_set.all().to(device)      # fixed order; uint8 images or float points
    n_train = all_real.size(0)

    partitioner = None
    if conditional:
        partitioner = DynamicPartitioner(
            n_samples=n_train,
            delta=config.delta,
            tolerance=config.collapse_tolerance,
            max_partitions=config.max_partitions,
            min_cluster_size=config.min_cluster_size,
            kmeans_iterations=config.kmeans_iterations,
            feature_normalize=config.feature_normalize,
            smoothing=config.smoothing,
            condition_discriminator=True,
            adaptive=config.adaptive,
            device=device,
        )

    # ---- dataset-specific evaluation setup ----------------------------------
    fid = None
    bins = None
    fixed_z = None
    mode_std = None
    if is_image:
        if config.use_fid:
            from training.fid import FIDEvaluator
            real_sets = {"train": train_set.all()}
            if val_set is not None:
                real_sets["val"] = val_set.all()
            fid = FIDEvaluator(device, real_sets, prdc_k=config.prdc_k)
        if config.use_bins:
            from training.bins import BinCoverage
            bins = BinCoverage(train_set.all(), n_bins=config.n_bins, device=device)
        fixed_z = torch.randn(
            64, config.latent_dim,
            generator=torch.Generator().manual_seed(config.seed + 1),
        ).to(device)
    else:
        mode_std = config.grid_std if config.dataset == "grid" else config.data_std

    def sample_fn(batch):
        z = torch.randn(batch, config.latent_dim, device=device)
        if conditional:
            return g_eval(z, partitioner.sample_labels(batch).to(device))
        return g_eval(z)

    metrics_file = os.path.join(config.output_dir, f"{model_name}_metrics.csv")
    columns = [
        "step", "d_loss", "g_gan_loss", "pair_loss",
        "covered_modes", "normalized_mode_entropy", "mean_within_mode_distance", "high_quality",
        "fid_train", "fid_val", "precision", "recall", "density", "coverage",
        "covered_bins", "bin_entropy", "bin_tv",
        "num_partitions", "collapse_score", "collapse_threshold",
        "num_collapsed", "d_real_mean", "d_real_p95",
        "partition_sizes",
    ]
    last_info = {}

    with open(metrics_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        print(f"[device] training on {device}")

        for step in range(1, config.steps + 1):
            # -------------------- Discriminator updates --------------------
            for _ in range(config.d_steps):
                # Uniform indices => y ~ Cat(alpha), x ~ P_r|y (Eq. 10).
                idx = torch.randint(n_train, (config.batch_size,), device=device)
                real = to_float(all_real[idx])
                z = torch.randn(config.batch_size, config.latent_dim, device=device)

                if conditional:
                    y_real = partitioner.labels[idx]
                    with torch.no_grad():
                        fake = G(z, y_real)
                    real_logits = D(real, y_real)
                    fake_logits = D(fake, y_real)
                else:
                    y_real = None
                    with torch.no_grad():
                        fake = G(z)
                    real_logits = D(real)
                    fake_logits = D(fake)

                d_loss = discriminator_logistic_loss(real_logits, fake_logits)
                if step % config.r1_interval == 0:
                    penalty = r1_penalty(D, real, y_real)
                    d_loss = d_loss + (
                        config.lambda_r1 * config.r1_interval / 2.0
                    ) * penalty

                opt_D.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_D.step()

            # ---------------------- Generator update -----------------------
            z = torch.randn(config.batch_size, config.latent_dim, device=device)
            if conditional:
                # Combined model: one label per batch so the pairing network
                # cannot read the condition. DynGAN-only: per-example labels.
                y_g = _sample_generator_labels(
                    partitioner, config.batch_size, device,
                    same_label=(model_name == "combined"),
                )
                fake = G(z, y_g)
            else:
                y_g = None
                fake = G(z)

            set_grad(D, False)
            fake_logits = D(fake, y_g) if conditional else D(fake)
            gan_loss = generator_logistic_loss(fake_logits)
            total_g = gan_loss
            p_loss = torch.zeros((), device=device)
            if use_pairing:
                p_loss = pairing_loss(P, fake, z)
                total_g = gan_loss + config.lambda_pair * p_loss

            opt_G.zero_grad(set_to_none=True)
            if use_pairing:
                opt_P.zero_grad(set_to_none=True)
            total_g.backward()
            opt_G.step()
            if use_pairing:
                opt_P.step()
            set_grad(D, True)

            if config.use_ema:
                _update_ema(G_ema, G, min(config.ema_decay, (1 + step) / (10 + step)))

            # ------------------- Dynamic repartitioning -------------------
            if conditional and step >= config.partition_warmup_steps:
                if step % config.partition_update_every == 0:
                    last_info = partitioner.update(D, all_real)
                    if "parents" in last_info:
                        _apply_partition_remap(
                            last_info["parents"], G, G_ema, D, opt_G, opt_D
                        )
                    print(
                        f"[partition update] step={step} "
                        f"score={last_info['collapse_score']:.4f} "
                        f"threshold={last_info['threshold']:.4f} "
                        f"above={last_info['num_collapsed']} "
                        f"D_mean={last_info['d_real_mean']:.4f} "
                        f"D_p95={last_info['d_real_p95']:.4f} "
                        f"partitions={last_info['num_partitions']} "
                        f"sizes={last_info['partition_sizes']} "
                        f"reason={last_info.get('reason', '')}"
                    )
                    candidates = last_info.get("candidate_splits", [])
                    if candidates:
                        summary = ", ".join(
                            f"{item['threshold']:.3f}:{item['collapsed']}/"
                            f"{item['covered']}"
                            f"{' split-ready' if item['can_split'] else ''}"
                            for item in candidates
                        )
                        print(f"[partition thresholds] collapsed/covered by cutoff: {summary}")
                elif step % config.observe_every == 0:
                    partitioner.observe(D, all_real)

            # ----------------------------- Logging -------------------------
            if step % config.log_every == 0:
                print(
                    f"step={step} d_loss={d_loss.item():.4f} "
                    f"g_loss={gan_loss.item():.4f} pair={p_loss.item():.4f} "
                    f"K={partitioner.num_partitions if conditional else 1}"
                )

            if step % config.eval_every == 0:
                row = {
                    "step": step,
                    "d_loss": d_loss.item(),
                    "g_gan_loss": gan_loss.item(),
                    "pair_loss": p_loss.item(),
                    "covered_modes": NAN, "normalized_mode_entropy": NAN,
                    "mean_within_mode_distance": NAN, "high_quality": NAN,
                    "fid_train": NAN, "fid_val": NAN,
                    "precision": NAN, "recall": NAN, "density": NAN, "coverage": NAN,
                    "covered_bins": NAN, "bin_entropy": NAN, "bin_tv": NAN,
                    "num_partitions": partitioner.num_partitions if conditional else 1,
                    "collapse_score": last_info.get("collapse_score", NAN),
                    "collapse_threshold": last_info.get("threshold", NAN),
                    "num_collapsed": last_info.get("num_collapsed", 0),
                    "d_real_mean": last_info.get("d_real_mean", NAN),
                    "d_real_p95": last_info.get("d_real_p95", NAN),
                    "partition_sizes": str(
                        partitioner.partition_sizes() if conditional else [n_train]
                    ),
                }
                if is_image:
                    if fid is not None:
                        scores = fid.evaluate(sample_fn, n=config.fid_samples)
                        row["fid_train"] = scores.get("fid_train", NAN)
                        row["fid_val"] = scores.get("fid_val", NAN)
                        for key in ("precision", "recall", "density", "coverage"):
                            row[key] = scores.get(f"prdc_{key}", NAN)
                    if bins is not None:
                        row.update(bins.evaluate(sample_fn, n=config.bin_samples))
                    _save_sample_grid(
                        g_eval, partitioner, fixed_z,
                        os.path.join(config.output_dir,
                                     f"{model_name}_samples_{step:06d}.png"),
                        conditional, device,
                    )
                else:
                    row.update(evaluate_mixture(
                        sample_fn, train_set.centers, mode_std,
                        n_samples=config.eval_samples,
                        batch_size=config.eval_batch_size,
                    ))
                    with torch.no_grad():
                        n_batches = -(-config.eval_samples // config.eval_batch_size)
                        fake_pts = torch.cat(
                            [sample_fn(config.eval_batch_size) for _ in range(n_batches)]
                        )[:config.eval_samples]
                    row.update(compute_prdc(all_real, fake_pts, k=config.prdc_k))
                writer.writerow(row)
                file.flush()
                print(row)

            if step % config.ckpt_every == 0:
                _save_checkpoint(
                    os.path.join(config.output_dir, f"{model_name}.pt"),
                    model_name, config, G, G_ema, D, P, partitioner, step,
                )

    _save_checkpoint(
        os.path.join(config.output_dir, f"{model_name}.pt"),
        model_name, config, G, G_ema, D, P, partitioner, config.steps,
    )
    return metrics_file
