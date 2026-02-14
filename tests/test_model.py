"""Tests for the EnCodec model forward pass and encoding/decoding."""

import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modules.seanet import SEANetEncoder, SEANetDecoder
from src.quantization.vq import ResidualVectorQuantizer
from src.models.encodec import EncodecModel, build_encodec_model


def _make_model(
    channels: int = 1,
    sample_rate: int = 32000,
    dimension: int = 64,
    n_filters: int = 16,
    ratios: list = [8, 5, 4, 2],
    n_q: int = 4,
    bins: int = 64,
) -> EncodecModel:
    """Create a small EncodecModel for testing."""
    import numpy as np
    hop_length = int(np.prod(ratios))

    encoder = SEANetEncoder(
        channels=channels, dimension=dimension, n_filters=n_filters,
        n_residual_layers=1, ratios=ratios, lstm=0, norm="none",
    )
    decoder = SEANetDecoder(
        channels=channels, dimension=dimension, n_filters=n_filters,
        n_residual_layers=1, ratios=ratios, lstm=0, norm="none",
    )
    quantizer = ResidualVectorQuantizer(
        dimension=dimension, n_q=n_q, bins=bins,
        kmeans_init=False, decay=0.99,
    )

    return EncodecModel(
        encoder=encoder, decoder=decoder, quantizer=quantizer,
        frame_rate=sample_rate // hop_length,
        sample_rate=sample_rate, channels=channels,
    )


class TestEncodecModel:
    """Test the EncodecModel class."""

    def test_forward(self):
        """Test full forward pass produces correct output shapes."""
        model = _make_model()
        x = torch.randn(2, 1, 32000)  # 1 second at 32kHz
        y, q_result = model(x)

        assert y.shape[0] == 2
        assert y.shape[1] == 1
        assert y.shape[2] == x.shape[2]  # Same length
        assert q_result.codes.shape[0] == 2
        assert q_result.codes.shape[1] == 4  # n_q codebooks

    def test_encode_decode(self):
        """Test that encode -> decode produces correct shapes."""
        model = _make_model()
        x = torch.randn(2, 1, 32000)

        codes = model.encode(x)
        assert codes.shape[0] == 2
        assert codes.shape[1] == 4  # n_q

        y = model.decode(codes)
        assert y.shape[0] == 2
        assert y.shape[1] == 1

    def test_bandwidth(self):
        """Test bandwidth computation."""
        model = _make_model(n_q=4, bins=1024)
        x = torch.randn(1, 1, 32000)
        _, q_result = model(x)

        # bandwidth = log2(bins) * n_q * frame_rate / 1000
        # frame_rate = 32000 / 320 = 100
        # expected = 10 * 4 * 100 / 1000 = 4.0 kbps
        assert q_result.bandwidth.item() > 0

    def test_set_num_codebooks(self):
        """Test dynamic codebook count adjustment."""
        model = _make_model(n_q=8)
        assert model.num_codebooks == 8

        model.set_num_codebooks(4)
        assert model.num_codebooks == 4

        x = torch.randn(1, 1, 32000)
        codes = model.encode(x)
        assert codes.shape[1] == 4


class TestSEANet:
    """Test SEANet encoder and decoder."""

    def test_encoder_output_shape(self):
        """Test encoder produces correct output dimensions."""
        encoder = SEANetEncoder(
            channels=1, dimension=64, n_filters=16,
            ratios=[8, 5, 4, 2], lstm=0, norm="none",
        )
        x = torch.randn(2, 1, 32000)
        z = encoder(x)

        import numpy as np
        hop = int(np.prod([8, 5, 4, 2]))
        expected_t = 32000 // hop
        assert z.shape == (2, 64, expected_t)

    def test_decoder_output_shape(self):
        """Test decoder reconstructs correct output dimensions."""
        decoder = SEANetDecoder(
            channels=1, dimension=64, n_filters=16,
            ratios=[8, 5, 4, 2], lstm=0, norm="none",
        )
        z = torch.randn(2, 64, 100)
        y = decoder(z)

        import numpy as np
        hop = int(np.prod([8, 5, 4, 2]))
        expected_t = 100 * hop
        assert y.shape == (2, 1, expected_t)


class TestResidualVectorQuantizer:
    """Test the Residual Vector Quantizer."""

    def test_forward(self):
        """Test quantizer forward pass."""
        rvq = ResidualVectorQuantizer(dimension=64, n_q=4, bins=64, kmeans_init=False)
        x = torch.randn(2, 64, 100)
        result = rvq(x, frame_rate=100)

        assert result.x.shape == x.shape
        assert result.codes.shape == (2, 4, 100)
        assert result.bandwidth.item() > 0

    def test_encode_decode(self):
        """Test encode and decode produce consistent shapes."""
        rvq = ResidualVectorQuantizer(dimension=64, n_q=4, bins=64, kmeans_init=False)
        x = torch.randn(2, 64, 100)

        codes = rvq.encode(x)
        assert codes.shape == (2, 4, 100)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
