"""Vector quantization modules."""

from .vq import ResidualVectorQuantizer
from .core_vq import EuclideanCodebook, VectorQuantization, ResidualVectorQuantization

__all__ = [
    "ResidualVectorQuantizer",
    "EuclideanCodebook",
    "VectorQuantization",
    "ResidualVectorQuantization",
]
