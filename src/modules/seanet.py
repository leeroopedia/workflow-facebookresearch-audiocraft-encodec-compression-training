"""SEANet encoder and decoder architectures for audio compression.

Implements the Streaming Encoder-decoder Architecture with Neural network (SEANet)
used in the EnCodec model. The encoder reduces audio to a low-dimensional latent
representation through progressive downsampling, and the decoder reconstructs audio
from the latent via progressive upsampling.

Based on AudioCraft's SEANet (audiocraft/modules/seanet.py).

Reference:
    Defossez et al., "High Fidelity Neural Audio Compression" (2022)
    https://arxiv.org/abs/2210.13438
"""

import math
import typing as tp

import numpy as np
import torch
import torch.nn as nn


def get_activation(name: str, **kwargs: tp.Any) -> nn.Module:
    """Get an activation function by name.

    Args:
        name: Activation name (e.g., 'ELU', 'ReLU', 'LeakyReLU').
        **kwargs: Keyword arguments for the activation.

    Returns:
        Activation module.
    """
    return getattr(nn, name)(**kwargs)


def get_norm(name: str, channels: int, **kwargs: tp.Any) -> nn.Module:
    """Get a normalization layer.

    Args:
        name: Norm type ('none', 'weight_norm', 'group_norm', etc.).
        channels: Number of channels.
        **kwargs: Additional arguments.

    Returns:
        Normalization module or identity.
    """
    if name == "none":
        return nn.Identity()
    elif name == "group_norm":
        return nn.GroupNorm(1, channels, **kwargs)
    else:
        return nn.Identity()


def apply_weight_norm(module: nn.Module, name: str = "weight_norm") -> nn.Module:
    """Apply weight normalization to convolution layers if specified."""
    if name == "weight_norm":
        for m in module.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.utils.parametrizations.weight_norm(m)
    return module


class CausalConv1d(nn.Module):
    """Causal 1D convolution with appropriate padding.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Convolution kernel size.
        stride: Convolution stride.
        dilation: Dilation factor.
        pad_mode: Padding mode for non-causal convolutions.
        causal: Whether to use causal (left-only) padding.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        pad_mode: str = "reflect",
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.pad_mode = pad_mode
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, dilation=dilation,
        )
        # Compute required padding
        effective_kernel = (kernel_size - 1) * dilation + 1
        self.padding_total = effective_kernel - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            x = nn.functional.pad(x, (self.padding_total, 0))
        else:
            pad_left = self.padding_total // 2
            pad_right = self.padding_total - pad_left
            if self.pad_mode == "reflect" and x.shape[-1] > 1:
                max_pad = x.shape[-1] - 1
                pad_left = min(pad_left, max_pad)
                pad_right = min(pad_right, max_pad)
            x = nn.functional.pad(x, (pad_left, pad_right), mode=self.pad_mode)
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    """Causal 1D transposed convolution for upsampling.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Kernel size.
        stride: Upsampling stride.
        causal: Whether to use causal mode.
        trim_right_ratio: Ratio of right-side trimming for causal mode.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        causal: bool = False,
        trim_right_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.trim_right_ratio = trim_right_ratio
        self.conv = nn.ConvTranspose1d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
        )
        # Padding to remove
        self.padding_total = kernel_size - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.causal:
            trim_right = math.ceil(self.padding_total * self.trim_right_ratio)
            trim_left = self.padding_total - trim_right
            if trim_left > 0:
                y = y[:, :, trim_left:]
            if trim_right > 0:
                y = y[:, :, :-trim_right]
        else:
            pad_left = self.padding_total // 2
            pad_right = self.padding_total - pad_left
            if pad_left > 0:
                y = y[:, :, pad_left:]
            if pad_right > 0:
                y = y[:, :, :-pad_right]
        return y


class SEANetResnetBlock(nn.Module):
    """Residual block used in SEANet encoder and decoder.

    Args:
        dim: Number of input and output channels.
        kernel_sizes: Kernel sizes for each convolution in the block.
        dilations: Dilation factors for each convolution.
        activation: Activation function name.
        activation_params: Parameters for the activation function.
        causal: Whether to use causal convolutions.
        pad_mode: Padding mode.
        compress: Compression factor for hidden dimension.
        true_skip: Use identity skip (True) or 1x1 conv skip (False).
    """

    def __init__(
        self,
        dim: int,
        kernel_sizes: tp.List[int] = [3, 1],
        dilations: tp.List[int] = [1, 1],
        activation: str = "ELU",
        activation_params: tp.Dict[str, tp.Any] = {"alpha": 1.0},
        causal: bool = False,
        pad_mode: str = "reflect",
        compress: int = 2,
        true_skip: bool = True,
    ) -> None:
        super().__init__()
        assert len(kernel_sizes) == len(dilations), "kernel_sizes and dilations must match"
        hidden = dim // compress

        layers = []
        for i, (k, d) in enumerate(zip(kernel_sizes, dilations)):
            in_ch = dim if i == 0 else hidden
            out_ch = dim if i == len(kernel_sizes) - 1 else hidden
            layers.append(get_activation(activation, **activation_params))
            layers.append(CausalConv1d(in_ch, out_ch, kernel_size=k, dilation=d,
                                       causal=causal, pad_mode=pad_mode))
        self.block = nn.Sequential(*layers)

        if true_skip:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = CausalConv1d(dim, dim, kernel_size=1, causal=causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.block(x)


class SLSTM(nn.Module):
    """LSTM wrapper that processes sequence data in [B, C, T] format.

    Args:
        dimension: Input and output feature dimension.
        num_layers: Number of LSTM layers.
    """

    def __init__(self, dimension: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dimension, dimension, num_layers=num_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> [B, T, C]
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        # [B, T, C] -> [B, C, T]
        return x.permute(0, 2, 1)


class SEANetEncoder(nn.Module):
    """SEANet encoder that maps audio waveforms to latent representations.

    The encoder progressively downsamples the input through strided convolutions,
    with residual blocks at each stage. An optional LSTM processes the final
    latent representation for capturing long-range dependencies.

    Args:
        channels: Number of input audio channels.
        dimension: Output latent dimension.
        n_filters: Base number of convolution filters.
        n_residual_layers: Number of residual blocks per downsampling stage.
        ratios: Downsampling ratios for each stage. The total downsampling
            factor (hop_length) is the product of all ratios.
        activation: Activation function name.
        activation_params: Parameters for the activation function.
        norm: Normalization type ('none', 'weight_norm', 'group_norm').
        kernel_size: Kernel size for initial and final convolutions.
        last_kernel_size: Kernel size for the final projection convolution.
        residual_kernel_size: Kernel size for residual block convolutions.
        dilation_base: Base for exponential dilation in residual blocks.
        causal: Whether to use causal convolutions.
        pad_mode: Padding mode for non-causal convolutions.
        true_skip: Use identity skip connections in residual blocks.
        compress: Hidden dimension compression factor in residual blocks.
        lstm: Number of LSTM layers (0 to disable).
        disable_norm_outer_blocks: Disable normalization in the first/last
            N blocks of the encoder/decoder.
    """

    def __init__(
        self,
        channels: int = 1,
        dimension: int = 128,
        n_filters: int = 32,
        n_residual_layers: int = 1,
        ratios: tp.List[int] = [8, 5, 4, 2],
        activation: str = "ELU",
        activation_params: tp.Dict[str, tp.Any] = {"alpha": 1.0},
        norm: str = "weight_norm",
        kernel_size: int = 7,
        last_kernel_size: int = 7,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        causal: bool = False,
        pad_mode: str = "reflect",
        true_skip: bool = True,
        compress: int = 2,
        lstm: int = 2,
        disable_norm_outer_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.dimension = dimension
        self.n_filters = n_filters
        self.ratios = list(reversed(ratios))  # Process from fine to coarse
        self.n_residual_layers = n_residual_layers
        self.hop_length = int(np.prod(ratios))

        # Initial convolution
        layers: tp.List[nn.Module] = [
            CausalConv1d(channels, n_filters, kernel_size=kernel_size,
                         causal=causal, pad_mode=pad_mode),
        ]

        # Downsampling stages
        for i, ratio in enumerate(self.ratios):
            n_in = n_filters * (2 ** i)
            n_out = n_filters * (2 ** (i + 1))

            # Residual blocks with exponential dilation
            for j in range(n_residual_layers):
                layers.append(
                    SEANetResnetBlock(
                        n_in,
                        kernel_sizes=[residual_kernel_size, 1],
                        dilations=[dilation_base ** j, 1],
                        activation=activation,
                        activation_params=activation_params,
                        causal=causal,
                        pad_mode=pad_mode,
                        compress=compress,
                        true_skip=true_skip,
                    )
                )

            # Downsampling convolution
            layers.append(get_activation(activation, **activation_params))
            layers.append(
                CausalConv1d(n_in, n_out, kernel_size=ratio * 2,
                             stride=ratio, causal=causal, pad_mode=pad_mode)
            )

        # LSTM layers
        final_dim = n_filters * (2 ** len(self.ratios))
        if lstm > 0:
            layers.append(SLSTM(final_dim, num_layers=lstm))

        # Final projection
        layers.append(get_activation(activation, **activation_params))
        layers.append(
            CausalConv1d(final_dim, dimension, kernel_size=last_kernel_size,
                         causal=causal, pad_mode=pad_mode)
        )

        self.model = nn.Sequential(*layers)

        # Apply weight normalization
        if norm == "weight_norm":
            apply_weight_norm(self, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio waveform to latent representation.

        Args:
            x: Input audio tensor [B, C, T].

        Returns:
            Latent representation [B, dimension, T // hop_length].
        """
        return self.model(x)


class SEANetDecoder(nn.Module):
    """SEANet decoder that reconstructs audio from latent representations.

    The decoder mirrors the encoder structure, progressively upsampling the
    latent representation back to the audio sample rate.

    Args:
        channels: Number of output audio channels.
        dimension: Input latent dimension.
        n_filters: Base number of convolution filters.
        n_residual_layers: Number of residual blocks per upsampling stage.
        ratios: Upsampling ratios for each stage.
        activation: Activation function name.
        activation_params: Parameters for the activation function.
        norm: Normalization type.
        kernel_size: Kernel size for initial and final convolutions.
        last_kernel_size: Kernel size for the final output convolution.
        residual_kernel_size: Kernel size for residual block convolutions.
        dilation_base: Base for exponential dilation.
        causal: Whether to use causal convolutions.
        pad_mode: Padding mode.
        true_skip: Use identity skip connections.
        compress: Hidden dimension compression factor.
        lstm: Number of LSTM layers (0 to disable).
        trim_right_ratio: Right trimming ratio for causal transposed convolutions.
        final_activation: Optional activation after last convolution.
        final_activation_params: Parameters for final activation.
        disable_norm_outer_blocks: Disable normalization in outer blocks.
    """

    def __init__(
        self,
        channels: int = 1,
        dimension: int = 128,
        n_filters: int = 32,
        n_residual_layers: int = 1,
        ratios: tp.List[int] = [8, 5, 4, 2],
        activation: str = "ELU",
        activation_params: tp.Dict[str, tp.Any] = {"alpha": 1.0},
        norm: str = "weight_norm",
        kernel_size: int = 7,
        last_kernel_size: int = 7,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        causal: bool = False,
        pad_mode: str = "reflect",
        true_skip: bool = True,
        compress: int = 2,
        lstm: int = 2,
        trim_right_ratio: float = 1.0,
        final_activation: tp.Optional[str] = None,
        final_activation_params: tp.Optional[tp.Dict[str, tp.Any]] = None,
        disable_norm_outer_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.dimension = dimension
        self.n_filters = n_filters
        self.ratios = ratios  # Not reversed for decoder
        self.n_residual_layers = n_residual_layers
        self.hop_length = int(np.prod(ratios))

        n_stages = len(ratios)
        initial_dim = n_filters * (2 ** n_stages)

        # Initial projection
        layers: tp.List[nn.Module] = [
            CausalConv1d(dimension, initial_dim, kernel_size=kernel_size,
                         causal=causal, pad_mode=pad_mode),
        ]

        # LSTM layers
        if lstm > 0:
            layers.append(SLSTM(initial_dim, num_layers=lstm))

        # Upsampling stages
        for i, ratio in enumerate(ratios):
            n_in = n_filters * (2 ** (n_stages - i))
            n_out = n_filters * (2 ** (n_stages - i - 1))

            # Upsampling transposed convolution
            layers.append(get_activation(activation, **activation_params))
            layers.append(
                CausalConvTranspose1d(
                    n_in, n_out, kernel_size=ratio * 2, stride=ratio,
                    causal=causal, trim_right_ratio=trim_right_ratio,
                )
            )

            # Residual blocks
            for j in range(n_residual_layers):
                layers.append(
                    SEANetResnetBlock(
                        n_out,
                        kernel_sizes=[residual_kernel_size, 1],
                        dilations=[dilation_base ** j, 1],
                        activation=activation,
                        activation_params=activation_params,
                        causal=causal,
                        pad_mode=pad_mode,
                        compress=compress,
                        true_skip=true_skip,
                    )
                )

        # Final convolution to audio channels
        layers.append(get_activation(activation, **activation_params))
        layers.append(
            CausalConv1d(n_filters, channels, kernel_size=last_kernel_size,
                         causal=causal, pad_mode=pad_mode)
        )

        # Optional final activation (e.g., Tanh)
        if final_activation is not None:
            layers.append(get_activation(final_activation, **(final_activation_params or {})))

        self.model = nn.Sequential(*layers)

        # Apply weight normalization
        if norm == "weight_norm":
            apply_weight_norm(self, norm)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to audio waveform.

        Args:
            z: Latent tensor [B, dimension, T_latent].

        Returns:
            Reconstructed audio [B, channels, T_latent * hop_length].
        """
        return self.model(z)
