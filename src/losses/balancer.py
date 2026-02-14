"""Gradient-based loss balancer for multi-objective training.

Rescales gradients from multiple loss components so that each contributes
proportionally to its configured weight, regardless of the raw gradient magnitudes.
This prevents any single loss from dominating training.

Based on AudioCraft's Balancer (audiocraft/losses/balancer.py).

Reference:
    Defossez et al., "High Fidelity Neural Audio Compression" (2022)
"""

import typing as tp

import torch
import torch.nn as nn


class Balancer(nn.Module):
    """Gradient balancer for multi-loss training.

    Computes partial gradients of each loss with respect to a reference
    tensor, normalizes them to target ratios, and applies the combined
    gradient via a backward hook. This ensures each loss contributes
    proportionally to its configured weight.

    Args:
        weights: Dictionary mapping loss names to their target weights.
        balance_grads: Whether to actually balance gradients. If False,
            uses standard weighted sum.
        total_norm: Target total gradient norm.
        ema_decay: Decay for exponential moving average of gradient norms.
        per_batch_item: Compute gradient norms per batch item.
        epsilon: Small constant for numerical stability.
        monitor: Whether to store gradient ratio metrics.
    """

    def __init__(
        self,
        weights: tp.Dict[str, float],
        balance_grads: bool = True,
        total_norm: float = 1.0,
        ema_decay: float = 0.999,
        per_batch_item: bool = True,
        epsilon: float = 1e-12,
        monitor: bool = False,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.balance_grads = balance_grads
        self.total_norm = total_norm
        self.ema_decay = ema_decay
        self.per_batch_item = per_batch_item
        self.epsilon = epsilon
        self.monitor = monitor

        # EMA of gradient norms per loss
        self._ema_norms: tp.Dict[str, float] = {}
        self._metrics: tp.Dict[str, float] = {}

    @property
    def metrics(self) -> tp.Dict[str, float]:
        """Return gradient ratio metrics if monitoring is enabled."""
        return dict(self._metrics)

    def backward(self, losses: tp.Dict[str, torch.Tensor], input_tensor: torch.Tensor) -> torch.Tensor:
        """Compute balanced gradients and backpropagate.

        Computes the gradient of each loss with respect to `input_tensor`,
        normalizes them to the target ratios, and backpropagates the
        combined gradient through `input_tensor`.

        Args:
            losses: Dictionary mapping loss names to scalar loss tensors.
                Only losses with names in self.weights and weight > 0
                are balanced.
            input_tensor: Reference tensor for gradient computation
                (typically the decoder output).

        Returns:
            Weighted sum of losses (for logging purposes).
        """
        # Filter to losses we care about
        active_losses = {
            k: v for k, v in losses.items()
            if k in self.weights and self.weights[k] > 0
        }

        if not active_losses:
            return sum(losses.values()) if losses else torch.tensor(0.0)

        if not self.balance_grads:
            # Simple weighted sum
            total = sum(self.weights.get(k, 1.0) * v for k, v in active_losses.items())
            total.backward()
            return total

        # Compute partial gradients
        norms = {}
        grads = {}
        for name, loss in active_losses.items():
            grad = torch.autograd.grad(
                loss, input_tensor, retain_graph=True, allow_unused=True,
            )[0]
            if grad is None:
                continue

            if self.per_batch_item:
                # Norm per batch item, then average
                dims = list(range(1, grad.ndim))
                norm = grad.norm(dim=dims).mean()
            else:
                norm = grad.norm()

            norms[name] = norm.item()
            grads[name] = grad

        if not grads:
            total = sum(self.weights.get(k, 1.0) * v for k, v in active_losses.items())
            total.backward()
            return total

        # Update EMA norms
        for name, norm in norms.items():
            if name in self._ema_norms:
                self._ema_norms[name] = (
                    self.ema_decay * self._ema_norms[name]
                    + (1 - self.ema_decay) * norm
                )
            else:
                self._ema_norms[name] = norm

        # Compute target ratios from weights
        total_weight = sum(self.weights[k] for k in grads)
        ratios = {k: self.weights[k] / total_weight for k in grads}

        # Rescale gradients
        combined_grad = torch.zeros_like(input_tensor)
        for name, grad in grads.items():
            ema_norm = max(self._ema_norms.get(name, 1.0), self.epsilon)
            scale = ratios[name] * self.total_norm / ema_norm
            combined_grad.add_(grad, alpha=scale)

            if self.monitor:
                self._metrics[f"grad_ratio_{name}"] = scale

        # Apply combined gradient
        input_tensor.backward(combined_grad)

        # Return weighted sum for logging
        total_loss = sum(self.weights.get(k, 1.0) * v for k, v in active_losses.items())
        return total_loss.detach()
