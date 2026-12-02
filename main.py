import argparse
import random

import numpy as np
import torch

from config import make_config
from training.trainer import train


def main():
    parser = argparse.ArgumentParser(description="GAN mode-collapse experiments")
    parser.add_argument("--dataset", choices=["ring", "grid", "ffhq"], default="ffhq")
    parser.add_argument("--model", default="baseline",
                        choices=["baseline", "pairing", "dyngan", "combined"])
    parser.add_argument("--data-root", default=None,
                        help="FFHQ: folder containing thumbnails128x128/")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--partition-warmup-steps", type=int, default=None)
    parser.add_argument("--partition-update-every", type=int, default=None)
    parser.add_argument("--observe-every", type=int, default=None)
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument("--max-partitions", type=int, default=None)
    parser.add_argument("--collapse-tolerance", type=float, default=None)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--smoothing", type=float, default=None,
                        help="EMA lambda for D(x); 0 disables smoothing")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--no-adaptive", action="store_true",
                        help="Skip Eq. (9) re-partitioning (DynGAN- ablation)")
    parser.add_argument("--no-fid", action="store_true")
    parser.add_argument("--base-ch", type=int, default=None,
                        help="conv width (default 64; 16 is much faster)")
    parser.add_argument("--feature-dim", type=int, default=None)
    parser.add_argument("--lambda-pair", type=float, default=None,
                        help="weight for pairing regularization (default 0.05)")
    parser.add_argument("--d-steps", type=int, default=None,
                        help="discriminator updates per generator update (default 1)")
    parser.add_argument("--subset", type=int, default=None,
                        help="use only the first N training images (fast tests)")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end test that forces a partition split")
    args = parser.parse_args()

    cfg = make_config(args.dataset)          # dataset preset first, CLI overrides after
    overrides = {
        "data_root": args.data_root, "steps": args.steps,
        "batch_size": args.batch_size, "seed": args.seed, "device": args.device,
        "output_dir": args.output_dir,
        "partition_warmup_steps": args.partition_warmup_steps,
        "partition_update_every": args.partition_update_every,
        "observe_every": args.observe_every,
        "min_cluster_size": args.min_cluster_size,
        "max_partitions": args.max_partitions,
        "collapse_tolerance": args.collapse_tolerance,
        "delta": args.delta, "smoothing": args.smoothing,
        "eval_every": args.eval_every,
        "base_ch": args.base_ch, "feature_dim": args.feature_dim,
        "lambda_pair": args.lambda_pair, "d_steps": args.d_steps,
    }
    if args.smoke:
        # Not a meaningful experiment: delta=1.0 / tolerance=0.0 force a split so
        # the partition + embedding-remap code path actually runs.
        for key, value in dict(
            steps=200, batch_size=16, base_ch=16, feature_dim=64,
            partition_warmup_steps=50, partition_update_every=50, observe_every=25,
            min_cluster_size=20, eval_every=100, log_every=25, ckpt_every=200,
            delta=1.0, collapse_tolerance=0.0, use_fid=False,
        ).items():
            setattr(cfg, key, value)
        if args.subset is None:
            args.subset = 2000

    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    if args.no_adaptive:
        cfg.adaptive = False
    if args.no_fid:
        cfg.use_fid = False

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if cfg.dataset in ("ring", "grid"):
        from data.synthetic import GaussianGrid, GaussianRing
        if cfg.dataset == "ring":
            train_set = GaussianRing(
                n=cfg.n_real, n_modes=cfg.n_modes,
                radius=cfg.data_radius, std=cfg.data_std,
            )
        else:
            train_set = GaussianGrid(
                n=cfg.n_real, grid_size=cfg.grid_size,
                spacing=cfg.grid_spacing, std=cfg.grid_std,
            )
        val_set = None
    else:
        from data.ffhq import FFHQDataset
        train_set = FFHQDataset(cfg.data_root, cfg.resolution, split="train")
        if args.subset:
            train_set.images = train_set.images[:args.subset]
        val_set = FFHQDataset(cfg.data_root, cfg.resolution, split="val") if cfg.use_fid else None

    print(f"dataset={cfg.dataset} model={args.model} device={cfg.device} "
          f"train={len(train_set.all())}")
    train(cfg, args.model, train_set, val_set)


if __name__ == "__main__":
    main()
