import torch
import torch.nn.functional as F


def discriminator_logistic_loss(real_logits, fake_logits):
    real_loss = F.binary_cross_entropy_with_logits(
        real_logits, torch.ones_like(real_logits)
    )
    fake_loss = F.binary_cross_entropy_with_logits(
        fake_logits, torch.zeros_like(fake_logits)
    )
    return real_loss + fake_loss


def generator_logistic_loss(fake_logits):
    return F.binary_cross_entropy_with_logits(
        fake_logits, torch.ones_like(fake_logits)
    )


def r1_penalty(discriminator, real, y=None):
    """Zero-centered gradient penalty on real data (optionally conditioned on y)."""
    real = real.detach().requires_grad_(True)
    logits = discriminator(real, y) if y is not None else discriminator(real)
    grad = torch.autograd.grad(
        outputs=logits.sum(), inputs=real, create_graph=True
    )[0]
    return grad.flatten(start_dim=1).square().sum(dim=1).mean()

# pairing loss
# i explained how the loss works in the report & details/PairingReg.txt
def pairing_loss(pairing_network, fake, z):

    scores = pairing_network(fake, z)
    targets = torch.arange(fake.size(0), device=fake.device)
    return F.cross_entropy(scores, targets)
