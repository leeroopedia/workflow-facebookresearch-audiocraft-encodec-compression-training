"""Scale-Invariant Signal-to-Noise Ratio (SI-SNR) loss.

Measures reconstruction fidelity in the time domain by computing
the ratio between the signal projection and the noise residual.

Based on AudioCraft's SISNR (audiocraft/losses/sisnr.py).
"""

import typing as tp

import torch
import torch.nn as nn


class SISNR(nn.Module):
    """Scale-Invariant Signal-to-Noise Ratio loss.

    Computes SI-SNR between predicted and reference audio signals.
    Optionally segments long audio into overlapping chunks for
    more stable computation.

    Args:
        sample_rate: Audio sample rate (used for segment length calculation).
        segment: Segment length in seconds for chunked evaluation.
            Set to None to compute over the full signal.
        overlap: Overlap fraction between segments (0-1).
        epsilon: Small constant for numerical stability.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        segment: tp.Optional[float] = 20.0,
        overlap: float = 0.5,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.segment = segment
        self.overlap = overlap
        self.epsilon = epsilon

    def _center(self, x: torch.Tensor) -> torch.Tensor:
        """Remove mean along the time dimension."""
        return x - x.mean(dim=-1, keepdim=True)

    def _sisnr(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Compute SI-SNR for a single pair.

        Args:
            estimate: Predicted signal [..., T].
            reference: Target signal [..., T].

        Returns:
            SI-SNR value in dB (higher is better).
        """
        estimate = self._center(estimate)
        reference = self._center(reference)

        # Projection: s_target = <s', s> * s / ||s||^2
        dot = (estimate * reference).sum(dim=-1, keepdim=True)
        s_target = dot * reference / (reference.pow(2).sum(dim=-1, keepdim=True) + self.epsilon)

        # Noise: e_noise = s' - s_target
        e_noise = estimate - s_target

        # SI-SNR in dB
        sisnr = 10 * torch.log10(
            s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + self.epsilon)
            + self.epsilon
        )
        return sisnr

    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Compute negative SI-SNR loss (lower is better for optimization).

        Args:
            estimate: Predicted audio [B, C, T].
            reference: Target audio [B, C, T].

        Returns:
            Negative mean SI-SNR (scalar loss for minimization).
        """
        if self.segment is not None:
            # Segment-based computation
            kernel_size = int(self.segment * self.sample_rate)
            stride = int(kernel_size * (1 - self.overlap))

            if estimate.shape[-1] >= kernel_size:
                # Unfold into overlapping segments
                estimate_segments = estimate.unfold(-1, kernel_size, stride)
                reference_segments = reference.unfold(-1, kernel_size, stride)

                # Compute SI-SNR per segment and average
                sisnr = self._sisnr(estimate_segments, reference_segments)
                return -sisnr.mean()

        # Full-signal computation
        sisnr = self._sisnr(estimate, reference)
        return -sisnr.mean()
