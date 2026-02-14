"""Residual Vector Quantizer wrapper for EnCodec.

Provides the high-level ResidualVectorQuantizer used in the EnCodec model,
with support for quantizer dropout, bandwidth computation, and codebook
count adjustment.

Based on AudioCraft's RVQ (audiocraft/quantization/vq.py).
"""

import math
import typing as tp
from dataclasses import dataclass

import torch
import torch.nn as nn

from .core_vq import ResidualVectorQuantization


@dataclass
class QuantizedResult:
    """Result of vector quantization.

    Attributes:
        x: Quantized representation [B, D, T].
        codes: Discrete codes [B, K, T].
        bandwidth: Estimated bandwidth in kbps.
        penalty: Commitment loss (or other quantization penalty).
    """
    x: torch.Tensor
    codes: torch.Tensor
    bandwidth: torch.Tensor
    penalty: torch.Tensor


class ResidualVectorQuantizer(nn.Module):
    """Residual Vector Quantizer with bandwidth tracking and codebook dropout.

    This module wraps ResidualVectorQuantization with additional features
    needed for the EnCodec training pipeline:
    - Bandwidth computation based on frame rate
    - Optional quantizer dropout during training (q_dropout)
    - Dynamic codebook count adjustment

    Args:
        dimension: Input representation dimension.
        n_q: Maximum number of quantizer layers (codebooks).
        q_dropout: Enable random quantizer dropout during training.
        bins: Number of entries per codebook.
        decay: EMA decay for codebook updates.
        kmeans_init: Initialize codebooks with k-means.
        kmeans_iters: Number of k-means iterations.
        threshold_ema_dead_code: Threshold for dead code replacement.
        orthogonal_reg_weight: Weight for orthogonal regularization loss.
        orthogonal_reg_active_codes_only: Only regularize active codes.
        orthogonal_reg_max_codes: Maximum codes for orthogonal regularization.
    """

    def __init__(
        self,
        dimension: int = 256,
        n_q: int = 8,
        q_dropout: bool = False,
        bins: int = 1024,
        decay: float = 0.99,
        kmeans_init: bool = True,
        kmeans_iters: int = 50,
        threshold_ema_dead_code: float = 2.0,
        orthogonal_reg_weight: float = 0.0,
        orthogonal_reg_active_codes_only: bool = False,
        orthogonal_reg_max_codes: tp.Optional[int] = None,
    ) -> None:
        super().__init__()
        self.max_n_q = n_q
        self.n_q = n_q
        self.q_dropout = q_dropout
        self.bins = bins
        self.orthogonal_reg_weight = orthogonal_reg_weight

        self.vq = ResidualVectorQuantization(
            n_q=n_q,
            dim=dimension,
            codebook_size=bins,
            decay=decay,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            threshold_ema_dead_code=threshold_ema_dead_code,
        )

    @property
    def total_codebooks(self) -> int:
        """Total number of codebooks available."""
        return self.max_n_q

    @property
    def num_codebooks(self) -> int:
        """Currently active number of codebooks."""
        return self.n_q

    def set_num_codebooks(self, n: int) -> None:
        """Set the number of active codebooks.

        Args:
            n: Number of codebooks to use (must be <= max_n_q).
        """
        assert 1 <= n <= self.max_n_q, f"n must be in [1, {self.max_n_q}], got {n}"
        self.n_q = n

    def forward(self, x: torch.Tensor, frame_rate: int) -> QuantizedResult:
        """Quantize input and compute bandwidth.

        Args:
            x: Input representation [B, D, T].
            frame_rate: Number of frames per second (for bandwidth calculation).

        Returns:
            QuantizedResult with quantized output, codes, bandwidth, and penalty.
        """
        n_q = self.n_q
        if self.training and self.q_dropout:
            # Random number of quantizers during training
            n_q = torch.randint(1, self.n_q + 1, (1,)).item()

        quantized, codes, commitment_loss = self.vq(x, n_q=n_q)

        # Compute bandwidth: bits_per_codebook * num_codebooks * frame_rate / 1000
        bw_per_q = math.log2(self.bins) * frame_rate / 1000.0  # kbps per codebook
        bandwidth = torch.tensor(bw_per_q * n_q, device=x.device)

        return QuantizedResult(
            x=quantized,
            codes=codes,
            bandwidth=bandwidth,
            penalty=commitment_loss,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to discrete codes without gradient computation.

        Args:
            x: Input tensor [B, D, T].

        Returns:
            Codes [B, K, T].
        """
        return self.vq.encode(x, n_q=self.n_q)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode codes to continuous representation.

        Args:
            codes: Discrete codes [B, K, T].

        Returns:
            Reconstructed representation [B, D, T].
        """
        return self.vq.decode(codes)
