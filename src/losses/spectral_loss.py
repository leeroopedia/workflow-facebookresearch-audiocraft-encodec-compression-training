"""Mel spectrogram losses for perceptual audio quality.

Provides mel-spectrogram-based loss functions at single and multiple
scales for capturing perceptual frequency characteristics.

Based on AudioCraft's spectral losses (audiocraft/losses/specloss.py).
"""

import typing as tp

import torch
import torch.nn as nn
import torchaudio


class MelSpectrogramWrapper(nn.Module):
    """Computes mel spectrograms with optional log scaling.

    Args:
        n_fft: FFT size.
        hop_length: Hop length in samples.
        win_length: Window length (defaults to n_fft).
        n_mels: Number of mel filterbank channels.
        sample_rate: Audio sample rate.
        f_min: Minimum frequency for mel filterbank.
        f_max: Maximum frequency for mel filterbank.
        log: Apply log scaling.
        normalized: Normalize STFT output.
        floor_level: Minimum value before log (avoids log(0)).
    """

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: tp.Optional[int] = None,
        n_mels: int = 80,
        sample_rate: int = 32000,
        f_min: float = 0.0,
        f_max: tp.Optional[float] = None,
        log: bool = True,
        normalized: bool = False,
        floor_level: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.log = log
        self.floor_level = floor_level

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=self.win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            normalized=normalized,
            center=False,
            power=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute mel spectrogram.

        Args:
            x: Audio tensor [B, C, T] or [B, T].

        Returns:
            Mel spectrogram tensor.
        """
        # Pad input
        pad_amount = self.n_fft // 2
        x = torch.nn.functional.pad(x, (pad_amount, pad_amount), mode="reflect")

        mel = self.mel_spec(x)
        if self.log:
            mel = torch.log(mel.clamp_min(self.floor_level))
        return mel


class MelSpectrogramL1Loss(nn.Module):
    """L1 loss on mel spectrograms.

    Args:
        sample_rate: Audio sample rate.
        n_fft: FFT size.
        hop_length: Hop length.
        n_mels: Number of mel channels.
        f_min: Minimum frequency.
        f_max: Maximum frequency.
        log: Apply log scaling.
        normalized: Normalize STFT.
        floor_level: Floor for log scaling.
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: tp.Optional[float] = None,
        log: bool = True,
        normalized: bool = False,
        floor_level: float = 1e-5,
    ) -> None:
        super().__init__()
        self.mel = MelSpectrogramWrapper(
            n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
            sample_rate=sample_rate, f_min=f_min, f_max=f_max,
            log=log, normalized=normalized, floor_level=floor_level,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute mel spectrogram L1 loss.

        Args:
            x: Predicted audio [B, C, T].
            y: Target audio [B, C, T].

        Returns:
            Scalar L1 loss.
        """
        return torch.nn.functional.l1_loss(self.mel(x), self.mel(y))


class MultiScaleMelSpectrogramLoss(nn.Module):
    """Multi-scale mel spectrogram loss.

    Computes mel spectrogram losses at multiple FFT resolutions using
    both L1 and L2 norms, with optional alpha weighting.

    Args:
        sample_rate: Audio sample rate.
        range_start: Starting exponent for FFT sizes (2^range_start).
        range_end: Ending exponent (exclusive) for FFT sizes.
        n_mels: Number of mel channels.
        f_min: Minimum frequency.
        f_max: Maximum frequency.
        normalized: Normalize STFT.
        alphas: Use sqrt-based alpha weighting per scale.
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        range_start: int = 6,
        range_end: int = 11,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: tp.Optional[float] = None,
        normalized: bool = False,
        alphas: bool = True,
    ) -> None:
        super().__init__()
        self.l1_losses = nn.ModuleList()
        self.l2_losses = nn.ModuleList()
        self.alphas: tp.List[float] = []

        for i in range(range_start, range_end):
            n_fft = 2 ** i
            hop_length = n_fft // 4
            alpha = (n_fft - 1) ** 0.5 if alphas else 1.0
            self.alphas.append(alpha)

            mel_kwargs = dict(
                n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
                sample_rate=sample_rate, f_min=f_min, f_max=f_max,
                log=True, normalized=normalized,
            )
            self.l1_losses.append(MelSpectrogramWrapper(**mel_kwargs))
            self.l2_losses.append(MelSpectrogramWrapper(**mel_kwargs))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute multi-scale mel spectrogram loss.

        Args:
            x: Predicted audio [B, C, T].
            y: Target audio [B, C, T].

        Returns:
            Scalar loss averaged across scales.
        """
        total = torch.tensor(0.0, device=x.device)
        for alpha, l1_mel, l2_mel in zip(self.alphas, self.l1_losses, self.l2_losses):
            mel_x_l1 = l1_mel(x)
            mel_y_l1 = l1_mel(y)
            mel_x_l2 = l2_mel(x)
            mel_y_l2 = l2_mel(y)

            l1 = torch.nn.functional.l1_loss(mel_x_l1, mel_y_l1)
            l2 = torch.nn.functional.mse_loss(mel_x_l2, mel_y_l2)
            total = total + alpha * (l1 + l2)

        return total / len(self.alphas)
