from dataclasses import dataclass


@dataclass
class Config:
    dataset: str = "ffhq"            # "ffhq", "ring" or "grid"

    # Reproducibility / runtime
    seed: int = 7
    device: str = "auto"
    output_dir: str = "../preview_runs"

    # FFHQ data (64x64 only)
    data_root: str = "../FFHQ"       # folder that contains thumbnails128x128/
    resolution: int = 64

    # Ring data
    n_real: int = 12000
    n_modes: int = 8
    data_radius: float = 2.0
    data_std: float = 0.08

    # Grid data (5x5 = 25 modes, as in the DynGAN / pairing papers)
    grid_size: int = 5
    grid_spacing: float = 2.0
    grid_std: float = 0.05

    batch_size: int = 64

    # Networks
    latent_dim: int = 128
    hidden_dim: int = 128            # ring MLPs
    base_ch: int = 64                # FFHQ conv nets
    feature_dim: int = 256
    max_partitions: int = 8
    label_dim: int = 16

    # Optimization
    steps: int = 100000
    d_steps: int = 1
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    lr_pair: float = 2e-4
    betas: tuple = (0.5, 0.999)
    use_ema: bool = True             # evaluate an EMA copy of G
    ema_decay: float = 0.999

    # Discriminator regularization (lazy R1)
    lambda_r1: float = 10.0
    r1_interval: int = 16

    # DynGAN collapse detection / partitioning
    delta: float = 0.1                  # paper: 0.1
    collapse_tolerance: float = 0.1     # tau; paper: 0.1
    smoothing: float = 0.9              # lambda; EMA of D(x) across observations
    adaptive: bool = True               # False = skip Eq. (9) ("DynGAN-" ablation)
    partition_warmup_steps: int = 20000
    partition_update_every: int = 5000
    observe_every: int = 1000
    min_cluster_size: int = 500
    kmeans_iterations: int = 50
    feature_normalize: bool = True

    # Pairing
    lambda_pair: float = 0.05        # paper: 0.05 (ablated 0.01 / 0.05 / 0.10)

    # Logging / evaluation
    log_every: int = 500
    eval_every: int = 5000
    ckpt_every: int = 10000
    use_fid: bool = True             # FFHQ only
    fid_samples: int = 10000
    eval_samples: int = 10000        # ring/grid only
    eval_batch_size: int = 1024      # ring/grid only
    prdc_k: int = 5                  # k for the k-NN balls in precision/recall/density/coverage
    use_bins: bool = True            # FFHQ only: pseudo-mode bin coverage
    n_bins: int = 20
    bin_samples: int = 5000


# Applied on top of the defaults above for the 2-D datasets (ring and grid).
RING_PRESET = dict(
    output_dir="runs_ring",
    batch_size=256,
    latent_dim=2,
    feature_dim=64,
    label_dim=8,
    steps=12000,
    lambda_r1=1.0,
    use_ema=False,
    partition_warmup_steps=2000,
    partition_update_every=500,
    observe_every=100,
    min_cluster_size=32,
    log_every=500,
    eval_every=500,
    ckpt_every=12000,
    use_fid=False,
)


# Extra overrides for the harder 25-mode grid (the DynGAN paper reaches ~16 partitions
# on it over 30k steps).
GRID_PRESET = dict(
    output_dir="runs_grid",
    n_real=25000,
    max_partitions=16,
    steps=30000,
    partition_warmup_steps=2000,
    partition_update_every=1000,
    eval_every=1000,
    ckpt_every=30000,
)


def make_config(dataset):
    cfg = Config(dataset=dataset)
    if dataset == "ffhq":
        # FFHQ discriminator scores crossed 0.60 early in training.
        cfg.delta = 2 / 3  # D(x) cutoff = 1 / (1 + delta) = 0.60
    if dataset in ("ring", "grid"):
        for key, value in RING_PRESET.items():
            setattr(cfg, key, value)
    if dataset == "grid":
        for key, value in GRID_PRESET.items():
            setattr(cfg, key, value)
    return cfg
