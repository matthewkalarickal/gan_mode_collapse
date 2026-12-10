import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# MLP family (2D ring)
# =============================================================================
class MLPGenerator(nn.Module):
    def __init__(self, latent_dim=2, output_dim=2, hidden_dim=128,
                 conditional=False, max_partitions=8, label_dim=8):
        super().__init__()
        self.conditional = conditional
        self.embedding = (
            nn.Embedding(max_partitions, label_dim) if conditional else None
        )
        input_dim = latent_dim + (label_dim if conditional else 0)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z, y=None):
        if self.conditional:
            if y is None:
                raise ValueError("Conditional generator requires partition labels.")
            if y.ndim != 1 or y.shape[0] != z.shape[0]:
                raise ValueError("y must have shape [batch_size].")
            z = torch.cat((z, self.embedding(y.long())), dim=1)
        return self.net(z)


class MLPDiscriminator(nn.Module):
    """Logits + penultimate features; projection conditioning if conditional."""

    def __init__(self, input_dim=2, hidden_dim=128, feature_dim=64,
                 conditional=False, max_partitions=8):
        super().__init__()
        self.conditional = conditional
        self.features = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, feature_dim), nn.LeakyReLU(0.2),
        )
        self.classifier = nn.Linear(feature_dim, 1)
        if conditional:
            self.embedding = nn.Embedding(max_partitions, feature_dim)
            nn.init.normal_(self.embedding.weight, std=0.02)
        else:
            self.embedding = None

    def forward(self, x, y=None, return_features=False):
        h = self.features(x)
        logits = self.classifier(h)
        if self.conditional:
            if y is None:
                raise ValueError("Conditional discriminator requires partition labels.")
            if y.ndim != 1 or y.shape[0] != x.shape[0]:
                raise ValueError("y must have shape [batch_size].")
            logits = logits + (self.embedding(y.long()) * h).sum(dim=1, keepdim=True)
        if return_features:
            return logits, h
        return logits


# this is our pairing networkkkk
class MLPPairingNetwork(nn.Module):
    def __init__(self, latent_dim=2, input_dim=2, embedding_dim=64):
        super().__init__()
        self.x_encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, embedding_dim),
        )
        self.z_encoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, embedding_dim),
        )

    def forward(self, x, z, temperature=0.1):
        x_emb = F.normalize(self.x_encoder(x), dim=1)
        z_emb = F.normalize(self.z_encoder(z), dim=1)
        return (x_emb @ z_emb.T) / temperature


# =============================================================================
# Conv family (FFHQ 64x64)
# =============================================================================
class ConvGenerator(nn.Module):
    """z (+ label embedding) -> 4x4 -> 8 -> 16 -> 32 -> 64x64 RGB in [-1, 1].
    GroupNorm (not BatchNorm) so single-label batches cannot leak the label."""

    def __init__(self, latent_dim=128, base_ch=64, conditional=False,
                 max_partitions=8, label_dim=16):
        super().__init__()
        self.conditional = conditional
        self.embedding = (
            nn.Embedding(max_partitions, label_dim) if conditional else None
        )
        in_dim = latent_dim + (label_dim if conditional else 0)
        ch = [base_ch * 8, base_ch * 4, base_ch * 2, base_ch, base_ch // 2]
        self.ch0 = ch[0]
        self.fc = nn.Linear(in_dim, ch[0] * 4 * 4)
        self.pre = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.ReLU(True))
        blocks = []
        for cin, cout in zip(ch[:-1], ch[1:]):
            blocks += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.GroupNorm(8, cout),
                nn.ReLU(True),
            ]
        self.blocks = nn.Sequential(*blocks)
        self.to_rgb = nn.Conv2d(ch[-1], 3, 3, padding=1)

    def forward(self, z, y=None):
        if self.conditional:
            if y is None:
                raise ValueError("Conditional generator requires partition labels.")
            if y.ndim != 1 or y.shape[0] != z.shape[0]:
                raise ValueError("y must have shape [batch_size].")
            z = torch.cat((z, self.embedding(y.long())), dim=1)
        h = self.fc(z).view(z.size(0), self.ch0, 4, 4)
        h = self.blocks(self.pre(h))
        return torch.tanh(self.to_rgb(h))


class ConvDiscriminator(nn.Module):
    """64x64 conv discriminator, no normalization layers (R1-friendly)."""

    def __init__(self, base_ch=64, feature_dim=256, conditional=False,
                 max_partitions=8):
        super().__init__()
        self.conditional = conditional
        ch = [3, base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
        layers = []
        for cin, cout in zip(ch[:-1], ch[1:]):           # 64->32->16->8->4
            layers += [nn.Conv2d(cin, cout, 4, 2, 1), nn.LeakyReLU(0.2)]
        self.convs = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch[-1] * 4 * 4, feature_dim),
            nn.LeakyReLU(0.2),
        )
        self.classifier = nn.Linear(feature_dim, 1)
        if conditional:
            self.embedding = nn.Embedding(max_partitions, feature_dim)
            nn.init.normal_(self.embedding.weight, std=0.02)
        else:
            self.embedding = None

    def forward(self, x, y=None, return_features=False):
        h = self.fc(self.convs(x))
        logits = self.classifier(h)
        if self.conditional:
            if y is None:
                raise ValueError("Conditional discriminator requires partition labels.")
            if y.ndim != 1 or y.shape[0] != x.shape[0]:
                raise ValueError("y must have shape [batch_size].")
            logits = logits + (self.embedding(y.long()) * h).sum(dim=1, keepdim=True)
        if return_features:
            return logits, h
        return logits


class ConvPairingNetwork(nn.Module):
    def __init__(self, latent_dim=128, embedding_dim=64):
        super().__init__()
        self.x_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, embedding_dim),
        )
        self.z_encoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(True),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x, z, temperature=0.1):
        x_emb = F.normalize(self.x_encoder(x), dim=1)
        z_emb = F.normalize(self.z_encoder(z), dim=1)
        return (x_emb @ z_emb.T) / temperature


# =============================================================================
# Factory + helpers
# =============================================================================
def build_networks(config, conditional, use_pairing):
    """Returns (G, D, P_or_None) for config.dataset."""
    if config.dataset in ("ring", "grid"):
        G = MLPGenerator(
            latent_dim=config.latent_dim, hidden_dim=config.hidden_dim,
            conditional=conditional, max_partitions=config.max_partitions,
            label_dim=config.label_dim,
        )
        D = MLPDiscriminator(
            hidden_dim=config.hidden_dim, feature_dim=config.feature_dim,
            conditional=conditional, max_partitions=config.max_partitions,
        )
        P = MLPPairingNetwork(config.latent_dim) if use_pairing else None
    elif config.dataset == "ffhq":
        assert config.resolution == 64, "conv networks are written for 64x64"
        G = ConvGenerator(
            latent_dim=config.latent_dim, base_ch=config.base_ch,
            conditional=conditional, max_partitions=config.max_partitions,
            label_dim=config.label_dim,
        )
        D = ConvDiscriminator(
            base_ch=config.base_ch, feature_dim=config.feature_dim,
            conditional=conditional, max_partitions=config.max_partitions,
        )
        P = ConvPairingNetwork(config.latent_dim) if use_pairing else None
    else:
        raise ValueError(f"unknown dataset {config.dataset!r}")
    return G, D, P


@torch.no_grad()
def remap_label_embeddings(module, parents):
    """Row i of the label embedding becomes a copy of old row parents[i]."""
    emb = getattr(module, "embedding", None)
    if emb is None:
        return
    w = emb.weight
    new = w.clone()
    for i, p in enumerate(parents):
        new[i] = w[p]
    w.copy_(new)
