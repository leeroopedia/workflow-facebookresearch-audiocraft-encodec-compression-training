"""EnCodec neural audio compression model.

Combines a SEANet encoder-decoder with a Residual Vector Quantizer
to compress audio waveforms into discrete token sequences and
reconstruct them. The model is trained with reconstruction,
spectral, and adversarial losses.

Based on AudioCraft's EncodecModel (audiocraft/models/encodec.py).

Reference:
    Defossez et al., "High Fidelity Neural Audio Compression" (2022)
    https://arxiv.org/abs/2210.13438
"""

import logging
import typing as tp
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..modules.seanet import SEANetEncoder, SEANetDecoder
from ..quantization.vq import ResidualVectorQuantizer, QuantizedResult

logger = logging.getLogger(__name__)


class CompressionModel(ABC, nn.Module):
    """Abstract base class for audio compression models.

    Defines the interface that all compression models must implement
    for encoding audio to discrete tokens and decoding back.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, QuantizedResult]:
        """Forward pass through encoder, quantizer, and decoder.

        Args:
            x: Input audio [B, C, T].

        Returns:
            Tuple of (reconstructed_audio, quantization_result).
        """
        ...

    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio to discrete codes.

        Args:
            x: Input audio [B, C, T].

        Returns:
            Codes [B, K, T_latent].
        """
        ...

    @abstractmethod
    def decode(self, codes: torch.Tensor, scale: tp.Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode discrete codes back to audio.

        Args:
            codes: Discrete codes [B, K, T_latent].
            scale: Optional volume scale for denormalization.

        Returns:
            Reconstructed audio [B, C, T].
        """
        ...

    @property
    @abstractmethod
    def channels(self) -> int:
        ...

    @property
    @abstractmethod
    def frame_rate(self) -> int:
        ...

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        ...

    @property
    @abstractmethod
    def cardinality(self) -> int:
        ...

    @property
    @abstractmethod
    def num_codebooks(self) -> int:
        ...

    @abstractmethod
    def set_num_codebooks(self, n: int) -> None:
        ...


class EncodecModel(CompressionModel):
    """EnCodec: End-to-End Neural Audio Codec.

    Compresses audio through:
    1. SEANet Encoder: waveform -> continuous latent [B, D, T/hop]
    2. Residual VQ: continuous latent -> discrete codes [B, K, T/hop]
    3. SEANet Decoder: quantized latent -> reconstructed waveform [B, C, T]

    Args:
        encoder: SEANet encoder module.
        decoder: SEANet decoder module.
        quantizer: Residual vector quantizer.
        frame_rate: Number of latent frames per second of audio.
        sample_rate: Audio sample rate in Hz.
        channels: Number of audio channels.
        causal: Whether the model uses causal convolutions.
        renormalize: Whether to normalize audio by volume before encoding
            and denormalize after decoding. Cannot be used with causal mode.
    """

    def __init__(
        self,
        encoder: SEANetEncoder,
        decoder: SEANetDecoder,
        quantizer: ResidualVectorQuantizer,
        frame_rate: int,
        sample_rate: int,
        channels: int,
        causal: bool = False,
        renormalize: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.quantizer = quantizer
        self._frame_rate = frame_rate
        self._sample_rate = sample_rate
        self._channels = channels
        self._causal = causal
        self._renormalize = renormalize

        if causal and renormalize:
            raise ValueError("Cannot use renormalize with causal mode")

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def frame_rate(self) -> int:
        return self._frame_rate

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def cardinality(self) -> int:
        """Number of entries per codebook."""
        return self.quantizer.bins

    @property
    def num_codebooks(self) -> int:
        """Currently active number of codebooks."""
        return self.quantizer.num_codebooks

    @property
    def total_codebooks(self) -> int:
        """Total number of codebooks."""
        return self.quantizer.total_codebooks

    def set_num_codebooks(self, n: int) -> None:
        """Set the number of active codebooks.

        Args:
            n: Number of codebooks to use.
        """
        self.quantizer.set_num_codebooks(n)

    def _preprocess(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, tp.Optional[torch.Tensor]]:
        """Preprocess input audio with optional volume normalization.

        Args:
            x: Input audio [B, C, T].

        Returns:
            Tuple of (processed audio, optional scale tensor).
        """
        scale = None
        if self._renormalize:
            # Compute per-batch RMS scale
            mono = x.mean(dim=1, keepdim=True)
            scale = mono.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8
            x = x / scale
        return x, scale

    def _postprocess(
        self, x: torch.Tensor, scale: tp.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Postprocess decoded audio with optional denormalization.

        Args:
            x: Decoded audio [B, C, T].
            scale: Volume scale from preprocessing.

        Returns:
            Denormalized audio.
        """
        if scale is not None:
            x = x * scale
        return x

    def forward(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, QuantizedResult]:
        """Full forward pass: encode -> quantize -> decode.

        Args:
            x: Input audio [B, C, T].

        Returns:
            Tuple of:
                - Reconstructed audio [B, C, T].
                - QuantizedResult with codes, bandwidth, and penalty.
        """
        x, scale = self._preprocess(x)

        # Encode
        emb = self.encoder(x)

        # Quantize
        q_result = self.quantizer(emb, self._frame_rate)

        # Decode
        out = self.decoder(q_result.x)

        out = self._postprocess(out, scale)
        return out, q_result

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio to discrete codes.

        Args:
            x: Input audio [B, C, T].

        Returns:
            Discrete codes [B, K, T_latent].
        """
        x, _ = self._preprocess(x)
        emb = self.encoder(x)
        return self.quantizer.encode(emb)

    def decode(self, codes: torch.Tensor, scale: tp.Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode discrete codes to audio.

        Args:
            codes: Discrete codes [B, K, T_latent].
            scale: Optional volume scale for denormalization.

        Returns:
            Reconstructed audio [B, C, T].
        """
        emb = self.quantizer.decode(codes)
        out = self.decoder(emb)
        return self._postprocess(out, scale)

    def decode_latent(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode codes to continuous latent representation (without audio decoding).

        Args:
            codes: Discrete codes [B, K, T_latent].

        Returns:
            Continuous latent [B, D, T_latent].
        """
        return self.quantizer.decode(codes)


def build_encodec_model(cfg: dict) -> EncodecModel:
    """Build an EncodecModel from a configuration dictionary.

    Args:
        cfg: Configuration with 'model' section containing architecture params.

    Returns:
        Configured EncodecModel instance.
    """
    model_cfg = cfg["model"]
    seanet_cfg = model_cfg.get("seanet", {})
    rvq_cfg = model_cfg.get("rvq", {})

    # Build encoder
    encoder = SEANetEncoder(
        channels=model_cfg.get("channels", 1),
        dimension=seanet_cfg.get("dimension", 128),
        n_filters=seanet_cfg.get("n_filters", 32),
        n_residual_layers=seanet_cfg.get("n_residual_layers", 1),
        ratios=seanet_cfg.get("ratios", [8, 5, 4, 2]),
        activation=seanet_cfg.get("activation", "ELU"),
        activation_params=seanet_cfg.get("activation_params", {"alpha": 1.0}),
        norm=seanet_cfg.get("norm", "weight_norm"),
        kernel_size=seanet_cfg.get("kernel_size", 7),
        last_kernel_size=seanet_cfg.get("last_kernel_size", 7),
        residual_kernel_size=seanet_cfg.get("residual_kernel_size", 3),
        dilation_base=seanet_cfg.get("dilation_base", 2),
        causal=model_cfg.get("causal", False),
        pad_mode=seanet_cfg.get("pad_mode", "reflect"),
        true_skip=seanet_cfg.get("true_skip", True),
        compress=seanet_cfg.get("compress", 2),
        lstm=seanet_cfg.get("lstm", 2),
        disable_norm_outer_blocks=seanet_cfg.get("disable_norm_outer_blocks", 0),
    )

    # Build decoder
    decoder_cfg = seanet_cfg.get("decoder", {})
    decoder = SEANetDecoder(
        channels=model_cfg.get("channels", 1),
        dimension=seanet_cfg.get("dimension", 128),
        n_filters=seanet_cfg.get("n_filters", 32),
        n_residual_layers=seanet_cfg.get("n_residual_layers", 1),
        ratios=seanet_cfg.get("ratios", [8, 5, 4, 2]),
        activation=seanet_cfg.get("activation", "ELU"),
        activation_params=seanet_cfg.get("activation_params", {"alpha": 1.0}),
        norm=seanet_cfg.get("norm", "weight_norm"),
        kernel_size=seanet_cfg.get("kernel_size", 7),
        last_kernel_size=seanet_cfg.get("last_kernel_size", 7),
        residual_kernel_size=seanet_cfg.get("residual_kernel_size", 3),
        dilation_base=seanet_cfg.get("dilation_base", 2),
        causal=model_cfg.get("causal", False),
        pad_mode=seanet_cfg.get("pad_mode", "reflect"),
        true_skip=seanet_cfg.get("true_skip", True),
        compress=seanet_cfg.get("compress", 2),
        lstm=seanet_cfg.get("lstm", 2),
        trim_right_ratio=decoder_cfg.get("trim_right_ratio", 1.0),
        final_activation=decoder_cfg.get("final_activation"),
    )

    # Build quantizer
    quantizer = ResidualVectorQuantizer(
        dimension=seanet_cfg.get("dimension", 128),
        n_q=rvq_cfg.get("n_q", 8),
        q_dropout=rvq_cfg.get("q_dropout", False),
        bins=rvq_cfg.get("bins", 1024),
        decay=rvq_cfg.get("decay", 0.99),
        kmeans_init=rvq_cfg.get("kmeans_init", True),
        kmeans_iters=rvq_cfg.get("kmeans_iters", 50),
        threshold_ema_dead_code=rvq_cfg.get("threshold_ema_dead_code", 2.0),
        orthogonal_reg_weight=rvq_cfg.get("orthogonal_reg_weight", 0.0),
    )

    # Compute frame rate
    sample_rate = model_cfg["sample_rate"]
    frame_rate = sample_rate // encoder.hop_length

    model = EncodecModel(
        encoder=encoder,
        decoder=decoder,
        quantizer=quantizer,
        frame_rate=frame_rate,
        sample_rate=sample_rate,
        channels=model_cfg.get("channels", 1),
        causal=model_cfg.get("causal", False),
        renormalize=model_cfg.get("renormalize", False),
    )

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Built EncodecModel: sr=%d, channels=%d, frame_rate=%d, "
        "codebooks=%d, bins=%d, params=%.2fM",
        sample_rate, model.channels, frame_rate,
        quantizer.num_codebooks, quantizer.bins,
        n_params / 1e6,
    )

    return model
