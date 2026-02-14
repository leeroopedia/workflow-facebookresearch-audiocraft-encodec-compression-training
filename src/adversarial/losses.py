"""Adversarial loss infrastructure for GAN-style training.

Provides modular adversarial losses that support configurable
discriminator architectures, loss functions (hinge, MSE), and
feature matching losses.

Based on AudioCraft's adversarial losses (audiocraft/adversarial/losses.py).
"""

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F


# Type aliases for adversarial loss functions
AdvLossType = tp.Callable[[torch.Tensor], torch.Tensor]
FeatLossType = tp.Callable[
    [tp.List[torch.Tensor], tp.List[torch.Tensor]], torch.Tensor
]

# ---- Built-in loss functions ----


def hinge_real_loss(x: torch.Tensor) -> torch.Tensor:
    """Hinge loss for real samples (discriminator)."""
    return -torch.mean(torch.clamp(x - 1, max=0))


def hinge_fake_loss(x: torch.Tensor) -> torch.Tensor:
    """Hinge loss for fake samples (discriminator)."""
    return -torch.mean(torch.clamp(-x - 1, max=0))


def hinge_loss(x: torch.Tensor) -> torch.Tensor:
    """Hinge loss for generator (maximize discriminator output)."""
    return -torch.mean(x)


def mse_real_loss(x: torch.Tensor) -> torch.Tensor:
    """MSE loss for real samples (discriminator target = 1)."""
    return F.mse_loss(x, torch.ones_like(x))


def mse_fake_loss(x: torch.Tensor) -> torch.Tensor:
    """MSE loss for fake samples (discriminator target = 0)."""
    return F.mse_loss(x, torch.zeros_like(x))


ADVERSARIAL_LOSSES: tp.Dict[str, tp.Tuple[AdvLossType, AdvLossType, AdvLossType]] = {
    "hinge": (hinge_loss, hinge_real_loss, hinge_fake_loss),
    "mse": (lambda x: mse_fake_loss(x), mse_real_loss, mse_fake_loss),
}


def get_adv_loss_fns(loss_type: str) -> tp.Tuple[AdvLossType, AdvLossType, AdvLossType]:
    """Get adversarial loss functions by type.

    Args:
        loss_type: Loss type ('hinge' or 'mse').

    Returns:
        Tuple of (generator_loss, real_loss, fake_loss) functions.
    """
    if loss_type not in ADVERSARIAL_LOSSES:
        raise ValueError(f"Unknown adversarial loss: {loss_type}. Choose from {list(ADVERSARIAL_LOSSES.keys())}")
    return ADVERSARIAL_LOSSES[loss_type]


class FeatureMatchingLoss(nn.Module):
    """Feature matching loss between discriminator intermediate representations.

    Computes L1 distance between feature maps of real and fake samples
    from discriminator hidden layers.

    Args:
        loss_fn: Loss function to use (default: L1Loss).
        normalize: Normalize by number of feature maps.
    """

    def __init__(
        self,
        loss_fn: nn.Module = nn.L1Loss(),
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.normalize = normalize

    def forward(
        self,
        fake_features: tp.List[torch.Tensor],
        real_features: tp.List[torch.Tensor],
    ) -> torch.Tensor:
        """Compute feature matching loss.

        Args:
            fake_features: Feature maps from discriminator on fake input.
            real_features: Feature maps from discriminator on real input.

        Returns:
            Scalar feature matching loss.
        """
        total = torch.tensor(0.0, device=fake_features[0].device)
        for ff, rf in zip(fake_features, real_features):
            total = total + self.loss_fn(ff, rf.detach())
        if self.normalize and len(fake_features) > 0:
            total = total / len(fake_features)
        return total


class AdversarialLoss(nn.Module):
    """Adversarial loss module combining discriminator and generator training.

    Manages a discriminator (adversary) and its optimizer, providing
    methods for both discriminator training (train_adv) and generator
    loss computation (forward).

    Args:
        adversary: Discriminator network. Must return (logits, features)
            where logits is a list of logit tensors and features is a
            list of lists of feature map tensors.
        optimizer: Optimizer for the discriminator.
        loss_type: Adversarial loss type ('hinge' or 'mse').
        feat_loss_fn: Optional feature matching loss function.
        normalize: Normalize losses by number of sub-discriminators.
    """

    def __init__(
        self,
        adversary: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_type: str = "hinge",
        feat_loss_fn: tp.Optional[FeatureMatchingLoss] = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.adversary = adversary
        self.optimizer = optimizer
        self.normalize = normalize
        self.feat_loss_fn = feat_loss_fn

        gen_loss, real_loss, fake_loss = get_adv_loss_fns(loss_type)
        self.gen_loss = gen_loss
        self.real_loss = real_loss
        self.fake_loss = fake_loss

    def train_adv(
        self, fake: torch.Tensor, real: torch.Tensor,
    ) -> torch.Tensor:
        """Train the discriminator on real and fake samples.

        Args:
            fake: Generated (fake) audio [B, C, T]. Detached from generator.
            real: Real audio [B, C, T].

        Returns:
            Discriminator loss (scalar).
        """
        self.optimizer.zero_grad()

        logits_real, _ = self.adversary(real)
        logits_fake, _ = self.adversary(fake.detach())

        loss = torch.tensor(0.0, device=fake.device)
        for lr, lf in zip(logits_real, logits_fake):
            loss = loss + self.real_loss(lr) + self.fake_loss(lf)

        if self.normalize and len(logits_real) > 0:
            loss = loss / len(logits_real)

        loss.backward()
        self.optimizer.step()

        return loss.detach()

    def forward(
        self, fake: torch.Tensor, real: torch.Tensor,
    ) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """Compute generator adversarial and feature matching losses.

        Args:
            fake: Generated audio [B, C, T].
            real: Real audio [B, C, T].

        Returns:
            Tuple of (adversarial_loss, feature_matching_loss).
        """
        logits_fake, features_fake = self.adversary(fake)
        logits_real, features_real = self.adversary(real)

        # Generator adversarial loss
        adv_loss = torch.tensor(0.0, device=fake.device)
        for lf in logits_fake:
            adv_loss = adv_loss + self.gen_loss(lf)
        if self.normalize and len(logits_fake) > 0:
            adv_loss = adv_loss / len(logits_fake)

        # Feature matching loss
        feat_loss = torch.tensor(0.0, device=fake.device)
        if self.feat_loss_fn is not None:
            # Flatten features across all sub-discriminators
            flat_fake = [f for feats in features_fake for f in feats]
            flat_real = [f for feats in features_real for f in feats]
            feat_loss = self.feat_loss_fn(flat_fake, flat_real)

        return adv_loss, feat_loss
