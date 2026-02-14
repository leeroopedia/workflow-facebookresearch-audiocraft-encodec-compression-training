"""Multi-Scale STFT Discriminator.

Operates on STFT representations at multiple time-frequency resolutions,
providing multi-scale adversarial feedback for audio generation quality.

Based on AudioCraft's MS-STFT discriminator
(audiocraft/adversarial/discriminators/msstftd.py).

Reference:
    Defossez et al., "High Fidelity Neural Audio Compression" (2022)
"""

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminatorSTFT(nn.Module):
    """Single-scale STFT-based discriminator.

    Applies STFT to the input audio, concatenates real and imaginary parts,
    and processes through a 2D convolutional network.

    Args:
        filters: Base number of convolutional filters.
        in_channels: Number of input audio channels.
        out_channels: Number of output channels (1 for binary discrimination).
        n_fft: FFT size.
        hop_length: STFT hop length.
        win_length: STFT window length.
        max_filters: Maximum filter count in any layer.
        filters_scale: Scale factor for filters per layer.
        kernel_size: 2D convolution kernel size.
        dilations: Dilation factors for convolutional layers.
        stride: 2D convolution stride.
        normalized: Whether to normalize STFT.
        activation: Activation function name.
        activation_params: Parameters for the activation.
    """

    def __init__(
        self,
        filters: int = 32,
        in_channels: int = 1,
        out_channels: int = 1,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        max_filters: int = 1024,
        filters_scale: int = 1,
        kernel_size: tp.Tuple[int, int] = (3, 9),
        dilations: tp.List[int] = [1, 2, 4],
        stride: tp.Tuple[int, int] = (1, 2),
        normalized: bool = True,
        activation: str = "LeakyReLU",
        activation_params: tp.Dict[str, tp.Any] = {"negative_slope": 0.2},
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.normalized = normalized

        self.register_buffer(
            "window", torch.hann_window(win_length), persistent=False,
        )

        # Input: STFT has 2 channels (real + imaginary)
        spec_channels = 2 * in_channels

        # Build convolutional layers
        layers = []

        # Initial convolution
        layers.append(nn.Conv2d(spec_channels, filters, kernel_size=kernel_size,
                                padding=self._get_padding(kernel_size)))
        layers.append(getattr(nn, activation)(**activation_params))

        # Dilated convolutions
        in_ch = filters
        for i, dilation in enumerate(dilations):
            out_ch = min(filters * (filters_scale ** (i + 1)), max_filters)
            layers.append(nn.Conv2d(
                in_ch, out_ch,
                kernel_size=kernel_size,
                stride=stride,
                dilation=(dilation, 1),
                padding=self._get_padding(kernel_size, (dilation, 1)),
            ))
            layers.append(getattr(nn, activation)(**activation_params))
            in_ch = out_ch

        # Output convolution
        layers.append(nn.Conv2d(in_ch, out_channels, kernel_size=(1, 1)))

        self.layers = nn.ModuleList(layers)

        # Apply weight norm
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                nn.utils.parametrizations.weight_norm(layer)

    @staticmethod
    def _get_padding(
        kernel_size: tp.Tuple[int, int],
        dilation: tp.Tuple[int, int] = (1, 1),
    ) -> tp.Tuple[int, int]:
        """Compute same-padding for 2D convolution."""
        return (
            (kernel_size[0] * dilation[0] - dilation[0]) // 2,
            (kernel_size[1] * dilation[1] - dilation[1]) // 2,
        )

    def forward(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, tp.List[torch.Tensor]]:
        """Run discriminator on audio input.

        Args:
            x: Audio tensor [B, C, T].

        Returns:
            Tuple of (logits, feature_maps) where logits is the final
            discriminator output and feature_maps is a list of
            intermediate activations.
        """
        # Compute STFT
        B, C, T = x.shape
        x_flat = x.reshape(B * C, T)
        spec = torch.stft(
            x_flat, self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            normalized=self.normalized,
            return_complex=True,
        )
        # [B*C, F, T'] -> real and imag -> [B, 2*C, F, T']
        spec_real = torch.view_as_real(spec)  # [B*C, F, T', 2]
        spec_real = spec_real.permute(0, 3, 1, 2)  # [B*C, 2, F, T']
        spec_real = spec_real.reshape(B, 2 * C, spec_real.shape[-2], spec_real.shape[-1])

        features = []
        h = spec_real
        for layer in self.layers:
            h = layer(h)
            if isinstance(layer, nn.Conv2d):
                features.append(h)

        return h, features


class MultiScaleSTFTDiscriminator(nn.Module):
    """Multi-Scale STFT Discriminator.

    Combines multiple single-scale STFT discriminators at different
    time-frequency resolutions for robust adversarial feedback.

    Args:
        filters: Base filter count for each sub-discriminator.
        in_channels: Number of input audio channels.
        out_channels: Output channels per sub-discriminator.
        n_ffts: List of FFT sizes for each scale.
        hop_lengths: List of hop lengths for each scale.
        win_lengths: List of window lengths for each scale.
        **kwargs: Additional arguments passed to DiscriminatorSTFT.
    """

    def __init__(
        self,
        filters: int = 32,
        in_channels: int = 1,
        out_channels: int = 1,
        n_ffts: tp.List[int] = [1024, 2048, 512, 256, 128],
        hop_lengths: tp.List[int] = [256, 512, 128, 64, 32],
        win_lengths: tp.List[int] = [1024, 2048, 512, 256, 128],
        **kwargs: tp.Any,
    ) -> None:
        super().__init__()
        assert len(n_ffts) == len(hop_lengths) == len(win_lengths), \
            "n_ffts, hop_lengths, and win_lengths must have the same length"

        self.discriminators = nn.ModuleList([
            DiscriminatorSTFT(
                filters=filters,
                in_channels=in_channels,
                out_channels=out_channels,
                n_fft=n_fft,
                hop_length=hop,
                win_length=win,
                **kwargs,
            )
            for n_fft, hop, win in zip(n_ffts, hop_lengths, win_lengths)
        ])

    def forward(
        self, x: torch.Tensor,
    ) -> tp.Tuple[tp.List[torch.Tensor], tp.List[tp.List[torch.Tensor]]]:
        """Run all sub-discriminators.

        Args:
            x: Audio tensor [B, C, T].

        Returns:
            Tuple of:
                - logits: List of logit tensors, one per sub-discriminator.
                - features: List of feature map lists, one per sub-discriminator.
        """
        all_logits = []
        all_features = []
        for disc in self.discriminators:
            logits, features = disc(x)
            all_logits.append(logits)
            all_features.append(features)
        return all_logits, all_features
