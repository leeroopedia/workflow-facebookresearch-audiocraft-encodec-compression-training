"""Adversarial training components."""

from .losses import AdversarialLoss, FeatureMatchingLoss
from .discriminators.msstftd import MultiScaleSTFTDiscriminator

__all__ = [
    "AdversarialLoss",
    "FeatureMatchingLoss",
    "MultiScaleSTFTDiscriminator",
]
