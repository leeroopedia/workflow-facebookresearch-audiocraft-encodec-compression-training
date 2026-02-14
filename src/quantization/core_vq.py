"""Core vector quantization primitives.

Implements EMA-updated codebooks with k-means initialization,
dead code replacement, and residual quantization.

Based on AudioCraft's core VQ (audiocraft/quantization/core_vq.py).
"""

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def ema_inplace(moving_avg: torch.Tensor, new: torch.Tensor, decay: float) -> None:
    """In-place exponential moving average update.

    Args:
        moving_avg: Current EMA value (modified in place).
        new: New observation.
        decay: Decay factor (0-1, higher = slower update).
    """
    moving_avg.data.mul_(decay).add_(new.data, alpha=1 - decay)


def laplace_smoothing(x: torch.Tensor, n_categories: int, epsilon: float = 1e-5) -> torch.Tensor:
    """Apply Laplace smoothing to categorical counts.

    Args:
        x: Count tensor.
        n_categories: Total number of categories.
        epsilon: Smoothing constant.

    Returns:
        Smoothed probability distribution.
    """
    return (x + epsilon) / (x.sum() + n_categories * epsilon)


def kmeans(
    samples: torch.Tensor,
    num_clusters: int,
    num_iters: int = 10,
) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Simple k-means clustering.

    Args:
        samples: Data points [N, D].
        num_clusters: Number of clusters.
        num_iters: Number of iterations.

    Returns:
        Tuple of (cluster means [K, D], assignments [N]).
    """
    dim = samples.shape[-1]
    # Random initialization
    indices = torch.randperm(samples.shape[0], device=samples.device)[:num_clusters]
    means = samples[indices]

    for _ in range(num_iters):
        # Assign samples to nearest mean
        dists = torch.cdist(samples, means)
        assignments = dists.argmin(dim=-1)

        # Update means
        new_means = torch.zeros_like(means)
        counts = torch.zeros(num_clusters, device=samples.device)
        new_means.scatter_add_(0, assignments.unsqueeze(-1).expand(-1, dim), samples)
        counts.scatter_add_(0, assignments, torch.ones_like(assignments, dtype=torch.float))

        # Avoid division by zero
        mask = counts > 0
        new_means[mask] /= counts[mask].unsqueeze(-1)
        # Keep old means for empty clusters
        new_means[~mask] = means[~mask]
        means = new_means

    return means, assignments


def orthogonal_loss_fn(t: torch.Tensor) -> torch.Tensor:
    """Compute orthogonal regularization loss for codebook vectors.

    Encourages codebook entries to be orthogonal to each other,
    promoting better codebook utilization.

    Reference: https://arxiv.org/abs/2112.00384

    Args:
        t: Codebook matrix [K, D].

    Returns:
        Scalar orthogonal loss.
    """
    n = t.shape[0]
    normed = F.normalize(t, dim=-1)
    cosine_sim = torch.mm(normed, normed.t())
    identity = torch.eye(n, device=t.device)
    return ((cosine_sim - identity) ** 2).sum() / (n * (n - 1))


class EuclideanCodebook(nn.Module):
    """Codebook with EMA-based updates and k-means initialization.

    Maintains a set of embedding vectors (codes) that are updated via
    exponential moving averages during training. Supports k-means
    initialization and dead code replacement.

    Args:
        dim: Dimension of each codebook vector.
        codebook_size: Number of vectors in the codebook.
        kmeans_init: Whether to initialize with k-means.
        kmeans_iters: Number of k-means iterations for initialization.
        decay: EMA decay factor for codebook updates.
        epsilon: Numerical stability constant.
        threshold_ema_dead_code: Threshold for replacing underused codes.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        decay: float = 0.8,
        epsilon: float = 1e-5,
        threshold_ema_dead_code: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.decay = decay
        self.epsilon = epsilon
        self.threshold_ema_dead_code = threshold_ema_dead_code

        # Initialize codebook
        init_fn = torch.zeros if kmeans_init else torch.randn
        embed = init_fn(codebook_size, dim)

        self.register_buffer("inited", torch.tensor([not kmeans_init], dtype=torch.bool))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())

    def init_embed_(self, data: torch.Tensor) -> None:
        """Initialize codebook from data using k-means.

        Args:
            data: Training data [N, D] for initialization.
        """
        if self.inited:
            return

        embed, _ = kmeans(data, self.codebook_size, self.kmeans_iters)
        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed)
        self.cluster_size.data.fill_(1.0)
        self.inited.data.fill_(True)

    def replace_(self, samples: torch.Tensor, mask: torch.Tensor) -> None:
        """Replace dead codebook entries with random training samples.

        Args:
            samples: Training samples [N, D] to sample replacements from.
            mask: Boolean mask [K] indicating which codes to replace.
        """
        n_replace = mask.sum().item()
        if n_replace == 0:
            return
        indices = torch.randperm(samples.shape[0], device=samples.device)[:n_replace]
        self.embed.data[mask] = samples[indices]
        self.embed_avg.data[mask] = samples[indices]
        self.cluster_size.data[mask] = 1.0

    def expire_codes_(self, batch_samples: torch.Tensor) -> None:
        """Replace codes whose usage count falls below threshold.

        Args:
            batch_samples: Current batch samples for replacement.
        """
        if self.threshold_ema_dead_code <= 0:
            return
        dead_mask = self.cluster_size < self.threshold_ema_dead_code
        self.replace_(batch_samples, dead_mask)

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Find nearest codebook entries.

        Args:
            x: Input tensor [N, D].

        Returns:
            Indices of nearest codes [N].
        """
        dists = torch.cdist(x, self.embed)
        return dists.argmin(dim=-1)

    def dequantize(self, indices: torch.Tensor) -> torch.Tensor:
        """Look up codebook vectors by index.

        Args:
            indices: Code indices [N].

        Returns:
            Codebook vectors [N, D].
        """
        return F.embedding(indices, self.embed)

    def forward(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """Quantize input and update codebook via EMA.

        Args:
            x: Input tensor [N, D].

        Returns:
            Tuple of (quantized vectors [N, D], code indices [N]).
        """
        flat_x = x.reshape(-1, self.dim)

        # Initialize if needed
        if self.training:
            self.init_embed_(flat_x)

        # Quantize
        indices = self.quantize(flat_x)
        quantized = self.dequantize(indices)

        # EMA codebook update
        if self.training:
            # Count assignments
            one_hot = F.one_hot(indices, self.codebook_size).float()
            cluster_size = one_hot.sum(0)
            embed_sum = one_hot.t() @ flat_x

            ema_inplace(self.cluster_size, cluster_size, self.decay)
            ema_inplace(self.embed_avg, embed_sum, self.decay)

            # Laplace smoothing
            cluster_size = laplace_smoothing(self.cluster_size, self.codebook_size, self.epsilon)
            self.embed.data.copy_(self.embed_avg / cluster_size.unsqueeze(-1))

            # Replace dead codes
            self.expire_codes_(flat_x)

        quantized = quantized.view_as(x)
        indices = indices.view(x.shape[:-1])
        return quantized, indices


class VectorQuantization(nn.Module):
    """Single-codebook vector quantization layer.

    Wraps EuclideanCodebook with input/output projections and
    commitment loss computation.

    Args:
        dim: Input/output dimension.
        codebook_size: Number of codes.
        codebook_dim: Internal codebook dimension (projected from dim).
        decay: EMA decay for codebook updates.
        epsilon: Numerical stability constant.
        kmeans_init: Use k-means initialization.
        kmeans_iters: K-means iterations.
        threshold_ema_dead_code: Dead code threshold.
        commitment_weight: Weight for commitment loss.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: tp.Optional[int] = None,
        decay: float = 0.8,
        epsilon: float = 1e-5,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        threshold_ema_dead_code: float = 2.0,
        commitment_weight: float = 1.0,
    ) -> None:
        super().__init__()
        codebook_dim = codebook_dim or dim
        requires_projection = codebook_dim != dim

        self.project_in = nn.Linear(dim, codebook_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if requires_projection else nn.Identity()
        self.commitment_weight = commitment_weight

        self.codebook = EuclideanCodebook(
            dim=codebook_dim,
            codebook_size=codebook_size,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            decay=decay,
            epsilon=epsilon,
            threshold_ema_dead_code=threshold_ema_dead_code,
        )

    def forward(self, x: torch.Tensor) -> tp.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize input tensor.

        Args:
            x: Input tensor [B, D, T].

        Returns:
            Tuple of (quantized [B, D, T], codes [B, T], commitment_loss).
        """
        # [B, D, T] -> [B, T, D]
        x = rearrange(x, "b d t -> b t d")
        x = self.project_in(x)

        quantized, indices = self.codebook(x)

        # Commitment loss
        commitment_loss = F.mse_loss(x, quantized.detach())

        # Straight-through estimator
        quantized = x + (quantized - x).detach()

        quantized = self.project_out(quantized)
        # [B, T, D] -> [B, D, T]
        quantized = rearrange(quantized, "b t d -> b d t")

        return quantized, indices, commitment_loss


class ResidualVectorQuantization(nn.Module):
    """Residual Vector Quantization with multiple codebook layers.

    Each layer quantizes the residual from the previous layer,
    progressively refining the approximation.

    Args:
        n_q: Number of quantizer layers (codebooks).
        **kwargs: Arguments passed to each VectorQuantization layer.
    """

    def __init__(self, n_q: int = 8, **kwargs: tp.Any) -> None:
        super().__init__()
        self.n_q = n_q
        self.layers = nn.ModuleList([VectorQuantization(**kwargs) for _ in range(n_q)])

    def forward(
        self, x: torch.Tensor, n_q: tp.Optional[int] = None,
    ) -> tp.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply residual vector quantization.

        Args:
            x: Input tensor [B, D, T].
            n_q: Number of quantizer layers to use (default: all).

        Returns:
            Tuple of (quantized [B, D, T], codes [B, K, T], total_commitment_loss).
        """
        n_q = n_q or self.n_q
        quantized_out = torch.zeros_like(x)
        residual = x
        all_codes = []
        all_losses = []

        for i, layer in enumerate(self.layers[:n_q]):
            quantized, codes, loss = layer(residual)
            residual = residual - quantized
            quantized_out = quantized_out + quantized
            all_codes.append(codes)
            all_losses.append(loss)

        # [B, K, T]
        all_codes_tensor = torch.stack(all_codes, dim=1)
        total_loss = torch.stack(all_losses).mean()

        return quantized_out, all_codes_tensor, total_loss

    def encode(self, x: torch.Tensor, n_q: tp.Optional[int] = None) -> torch.Tensor:
        """Encode input to discrete codes.

        Args:
            x: Input tensor [B, D, T].
            n_q: Number of quantizer layers to use.

        Returns:
            Codes tensor [B, K, T].
        """
        n_q = n_q or self.n_q
        residual = x
        all_codes = []

        for layer in self.layers[:n_q]:
            quantized, codes, _ = layer(residual)
            residual = residual - quantized
            all_codes.append(codes)

        return torch.stack(all_codes, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode discrete codes to continuous representation.

        Args:
            codes: Code tensor [B, K, T].

        Returns:
            Reconstructed representation [B, D, T].
        """
        quantized_out = torch.zeros(
            codes.shape[0], self.layers[0].codebook.codebook.dim, codes.shape[-1],
            device=codes.device,
        )
        for i, layer in enumerate(self.layers[:codes.shape[1]]):
            # Look up each codebook
            code_i = codes[:, i]  # [B, T]
            # [B, T] -> [B, T, D]
            emb = layer.codebook.dequantize(code_i.reshape(-1))
            emb = emb.view(codes.shape[0], codes.shape[-1], -1)
            emb = layer.project_out(emb)
            quantized_out = quantized_out + rearrange(emb, "b t d -> b d t")

        return quantized_out
