"""STFT-based spectral losses for audio reconstruction.

Implements spectral convergence loss and log-magnitude loss at single
and multiple STFT resolutions for measuring reconstruction fidelity
in the frequency domain.

Based on AudioCraft's STFT losses (audiocraft/losses/stftloss.py).
"""

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConvergenceLoss(nn.Module):
    """Spectral convergence loss.

    Measures the Frobenius norm of the difference between target and
    predicted magnitude spectrograms, normalized by the target norm.
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        """Compute spectral convergence loss.

        Args:
            x_mag: Predicted magnitude spectrogram.
            y_mag: Target magnitude spectrogram.

        Returns:
            Scalar loss value.
        """
        return torch.norm(y_mag - x_mag, p="fro") / (torch.norm(y_mag, p="fro") + self.epsilon)


class LogSTFTMagnitudeLoss(nn.Module):
    """Log STFT magnitude loss.

    Computes L1 loss on log-scale magnitude spectrograms.
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        """Compute log STFT magnitude loss.

        Args:
            x_mag: Predicted magnitude spectrogram.
            y_mag: Target magnitude spectrogram.

        Returns:
            Scalar loss value.
        """
        return F.l1_loss(torch.log(x_mag + self.epsilon), torch.log(y_mag + self.epsilon))


class STFTLoss(nn.Module):
    """Single-resolution STFT loss combining spectral convergence and magnitude.

    Args:
        n_fft: FFT size.
        hop_length: Hop length.
        win_length: Window length.
        factor_sc: Weight for spectral convergence loss.
        factor_mag: Weight for log magnitude loss.
        normalized: Whether to use normalized STFT.
    """

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 120,
        win_length: int = 600,
        factor_sc: float = 0.1,
        factor_mag: float = 0.1,
        normalized: bool = False,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.normalized = normalized
        self.factor_sc = factor_sc
        self.factor_mag = factor_mag

        self.sc_loss = SpectralConvergenceLoss()
        self.mag_loss = LogSTFTMagnitudeLoss()

        self.register_buffer(
            "window", torch.hann_window(win_length), persistent=False,
        )

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        """Compute STFT magnitude."""
        # Flatten batch + channel dims
        B, C, T = x.shape
        x = x.reshape(B * C, T)

        # Pad if needed
        pad_amount = (self.n_fft - self.hop_length) // 2
        x = F.pad(x, (pad_amount, pad_amount), mode="reflect")

        spec = torch.stft(
            x, self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            normalized=self.normalized,
            return_complex=True,
        )
        return spec.abs()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute STFT loss.

        Args:
            x: Predicted audio [B, C, T].
            y: Target audio [B, C, T].

        Returns:
            Scalar loss value.
        """
        x_mag = self._stft(x)
        y_mag = self._stft(y)
        sc = self.sc_loss(x_mag, y_mag)
        mag = self.mag_loss(x_mag, y_mag)
        return self.factor_sc * sc + self.factor_mag * mag


class MRSTFTLoss(nn.Module):
    """Multi-Resolution STFT Loss.

    Computes STFT losses at multiple time-frequency resolutions and
    averages them for a robust spectral reconstruction objective.

    Args:
        n_ffts: List of FFT sizes.
        hop_lengths: List of hop lengths.
        win_lengths: List of window lengths.
        factor_sc: Weight for spectral convergence.
        factor_mag: Weight for log magnitude.
        normalized: Whether to normalize STFT.
    """

    def __init__(
        self,
        n_ffts: tp.List[int] = [1024, 2048, 512],
        hop_lengths: tp.List[int] = [120, 240, 50],
        win_lengths: tp.List[int] = [600, 1200, 240],
        factor_sc: float = 0.1,
        factor_mag: float = 0.1,
        normalized: bool = False,
    ) -> None:
        super().__init__()
        assert len(n_ffts) == len(hop_lengths) == len(win_lengths), \
            "n_ffts, hop_lengths, and win_lengths must have the same length"

        self.losses = nn.ModuleList([
            STFTLoss(
                n_fft=n_fft, hop_length=hop, win_length=win,
                factor_sc=factor_sc, factor_mag=factor_mag,
                normalized=normalized,
            )
            for n_fft, hop, win in zip(n_ffts, hop_lengths, win_lengths)
        ])

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute multi-resolution STFT loss.

        Args:
            x: Predicted audio [B, C, T].
            y: Target audio [B, C, T].

        Returns:
            Averaged loss across all resolutions.
        """
        total = torch.tensor(0.0, device=x.device)
        for loss_fn in self.losses:
            total = total + loss_fn(x, y)
        return total / len(self.losses)
