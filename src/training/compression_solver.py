"""Compression training solver for EnCodec models.

Manages the full training loop with alternating generator and discriminator
updates, gradient-based loss balancing, EMA weight tracking, evaluation,
and checkpoint management.

Based on AudioCraft's CompressionSolver (audiocraft/solvers/compression.py).
"""

import copy
import logging
import time
import typing as tp
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..models.encodec import EncodecModel, build_encodec_model
from ..losses.balancer import Balancer
from ..losses.stft_loss import MRSTFTLoss
from ..losses.spectral_loss import MultiScaleMelSpectrogramLoss
from ..losses.sisnr import SISNR
from ..adversarial.losses import AdversarialLoss, FeatureMatchingLoss
from ..adversarial.discriminators.msstftd import MultiScaleSTFTDiscriminator
from ..utils.checkpoint import save_checkpoint, load_checkpoint

logger = logging.getLogger(__name__)


class CompressionSolver:
    """Training solver for EnCodec compression models.

    Orchestrates the training loop with:
    - Generator (encoder-decoder-quantizer) optimization
    - Discriminator training with configurable frequency
    - Gradient-based loss balancing across multiple objectives
    - EMA model tracking
    - Periodic evaluation and checkpoint saving

    Args:
        cfg: Configuration dictionary (loaded from YAML).
        device: Training device.
    """

    def __init__(self, cfg: dict, device: torch.device = torch.device("cuda")) -> None:
        self.cfg = cfg
        self.device = device
        self.epoch = 0

        # Build model
        self.model = build_encodec_model(cfg).to(device)

        # Build EMA model
        self.ema_model: tp.Optional[EncodecModel] = None
        ema_cfg = cfg.get("training", {}).get("ema", {})
        if ema_cfg.get("use", False):
            self.ema_model = copy.deepcopy(self.model)
            self.ema_model.requires_grad_(False)
            self.ema_decay = ema_cfg.get("decay", 0.99)
            logger.info("EMA enabled with decay=%.4f", self.ema_decay)

        # Build optimizer
        train_cfg = cfg.get("training", {})
        opt_name = train_cfg.get("optimizer", "adam")
        lr = train_cfg.get("lr", 3e-4)
        betas = tuple(train_cfg.get("betas", [0.5, 0.9]))
        weight_decay = train_cfg.get("weight_decay", 0.0)

        if opt_name == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay,
            )
        elif opt_name == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

        # Build losses
        self._build_losses(cfg)

        # Build balancer
        balancer_cfg = cfg.get("losses", {}).get("balancer", {})
        loss_weights = cfg.get("losses", {}).get("weights", {})
        # Only balance non-adversarial losses with positive weight
        balanced_weights = {
            k: v for k, v in loss_weights.items()
            if k not in ("adv", "feat") and v > 0
        }
        self.balancer = Balancer(
            weights=balanced_weights,
            balance_grads=balancer_cfg.get("balance_grads", True),
            total_norm=balancer_cfg.get("total_norm", 1.0),
            ema_decay=balancer_cfg.get("ema_decay", 0.999),
            per_batch_item=balancer_cfg.get("per_batch_item", True),
            epsilon=balancer_cfg.get("epsilon", 1e-12),
        )

        # Training state
        self.rng = torch.Generator(device="cpu")
        self.max_norm = train_cfg.get("max_norm", 0.0)

    def _build_losses(self, cfg: dict) -> None:
        """Build reconstruction, spectral, and adversarial losses."""
        loss_cfg = cfg.get("losses", {})
        loss_weights = loss_cfg.get("weights", {})
        model_cfg = cfg.get("model", {})
        sample_rate = model_cfg.get("sample_rate", 32000)

        # Reconstruction losses
        self.aux_losses: tp.Dict[str, nn.Module] = {}
        self.info_losses: tp.Dict[str, nn.Module] = {}

        # L1 time-domain loss
        if "l1" in loss_weights:
            if loss_weights["l1"] > 0:
                self.aux_losses["l1"] = nn.L1Loss()
            else:
                self.info_losses["l1"] = nn.L1Loss()

        # Multi-scale mel spectrogram loss
        if loss_weights.get("msspec", 0) > 0:
            msspec_cfg = loss_cfg.get("msspec", {})
            self.aux_losses["msspec"] = MultiScaleMelSpectrogramLoss(
                sample_rate=msspec_cfg.get("sample_rate", sample_rate),
                range_start=msspec_cfg.get("range_start", 6),
                range_end=msspec_cfg.get("range_end", 11),
                n_mels=msspec_cfg.get("n_mels", 64),
                f_min=msspec_cfg.get("f_min", 0.0),
                normalized=msspec_cfg.get("normalized", False),
                alphas=msspec_cfg.get("alphas", True),
            ).to(self.device)

        # SI-SNR loss
        if loss_weights.get("sisnr", 0) > 0:
            sisnr_cfg = loss_cfg.get("sisnr", {})
            self.aux_losses["sisnr"] = SISNR(
                sample_rate=sisnr_cfg.get("sample_rate", sample_rate),
                segment=sisnr_cfg.get("segment", 5.0),
                overlap=sisnr_cfg.get("overlap", 0.5),
            ).to(self.device)
        elif "sisnr" in loss_weights:
            sisnr_cfg = loss_cfg.get("sisnr", {})
            self.info_losses["sisnr"] = SISNR(
                sample_rate=sisnr_cfg.get("sample_rate", sample_rate),
                segment=sisnr_cfg.get("segment", 5.0),
                overlap=sisnr_cfg.get("overlap", 0.5),
            ).to(self.device)

        # Adversarial losses
        adv_cfg = cfg.get("adversarial", {})
        self.adv_losses: tp.Dict[str, AdversarialLoss] = {}
        self.adv_every = adv_cfg.get("every", 1)
        self.adv_weight = loss_weights.get("adv", 0.0)
        self.feat_weight = loss_weights.get("feat", 0.0)

        if self.adv_weight > 0:
            for adv_name in adv_cfg.get("adversaries", ["msstftd"]):
                if adv_name == "msstftd":
                    disc_cfg = adv_cfg.get("msstftd", {})
                    discriminator = MultiScaleSTFTDiscriminator(
                        filters=disc_cfg.get("filters", 32),
                        in_channels=model_cfg.get("channels", 1),
                        out_channels=disc_cfg.get("out_channels", 1),
                        n_ffts=disc_cfg.get("n_ffts", [1024, 2048, 512, 256, 128]),
                        hop_lengths=disc_cfg.get("hop_lengths", [256, 512, 128, 64, 32]),
                        win_lengths=disc_cfg.get("win_lengths", [1024, 2048, 512, 256, 128]),
                        activation=disc_cfg.get("activation", "LeakyReLU"),
                        activation_params=disc_cfg.get("activation_params", {"negative_slope": 0.2}),
                    ).to(self.device)

                    disc_optimizer = torch.optim.Adam(
                        discriminator.parameters(),
                        lr=cfg.get("training", {}).get("lr", 3e-4),
                        betas=tuple(cfg.get("training", {}).get("betas", [0.5, 0.9])),
                    )

                    feat_loss_fn = None
                    if self.feat_weight > 0:
                        feat_loss_fn = FeatureMatchingLoss(
                            loss_fn=nn.L1Loss(),
                            normalize=True,
                        )

                    self.adv_losses[adv_name] = AdversarialLoss(
                        adversary=discriminator,
                        optimizer=disc_optimizer,
                        loss_type=adv_cfg.get("adv_loss", "hinge"),
                        feat_loss_fn=feat_loss_fn,
                        normalize=True,
                    )

    def run_step(
        self, idx: int, batch: torch.Tensor,
    ) -> tp.Dict[str, float]:
        """Execute one training step.

        Performs:
        1. Forward pass through encoder -> quantizer -> decoder
        2. Compute reconstruction and spectral losses
        3. Balance gradients and update generator
        4. Train discriminator (if applicable)
        5. Update EMA model

        Args:
            idx: Step index within the epoch.
            batch: Audio batch [B, C, T].

        Returns:
            Dictionary of metric values for logging.
        """
        metrics: tp.Dict[str, float] = {}
        y = batch.to(self.device)

        # Forward pass
        self.model.train()
        self.optimizer.zero_grad()

        y_pred, q_result = self.model(y)

        # Trim to same length
        min_len = min(y.shape[-1], y_pred.shape[-1])
        y = y[..., :min_len]
        y_pred = y_pred[..., :min_len]

        # Compute reconstruction losses
        losses: tp.Dict[str, torch.Tensor] = {}

        for name, loss_fn in self.aux_losses.items():
            if name == "l1":
                losses[name] = loss_fn(y_pred, y)
            elif name in ("msspec", "mel"):
                losses[name] = loss_fn(y_pred, y)
            elif name == "sisnr":
                losses[name] = loss_fn(y_pred, y)

        # Info-only losses (for monitoring, not backprop)
        for name, loss_fn in self.info_losses.items():
            with torch.no_grad():
                if name == "l1":
                    metrics[f"info_{name}"] = loss_fn(y_pred, y).item()
                elif name == "sisnr":
                    metrics[f"info_{name}"] = loss_fn(y_pred, y).item()

        # Balanced gradient backward for reconstruction losses
        if losses:
            balanced_loss = self.balancer.backward(losses, y_pred)
            metrics["balanced_loss"] = balanced_loss.item()

        # Commitment/penalty loss from quantizer
        if q_result.penalty.requires_grad:
            q_result.penalty.backward()
        metrics["penalty"] = q_result.penalty.item()
        metrics["bandwidth"] = q_result.bandwidth.item()

        # Log individual losses
        for name, loss in losses.items():
            metrics[name] = loss.item()

        # Adversarial losses
        if self.adv_weight > 0 and idx % self.adv_every == 0:
            for adv_name, adv_loss_module in self.adv_losses.items():
                # Train discriminator
                disc_loss = adv_loss_module.train_adv(y_pred.detach(), y)
                metrics[f"disc_{adv_name}"] = disc_loss.item()

                # Generator adversarial + feature matching loss
                adv_loss, feat_loss = adv_loss_module(y_pred, y)

                if self.adv_weight > 0:
                    (self.adv_weight * adv_loss).backward(retain_graph=True)
                    metrics[f"adv_{adv_name}"] = adv_loss.item()

                if self.feat_weight > 0:
                    (self.feat_weight * feat_loss).backward()
                    metrics[f"feat_{adv_name}"] = feat_loss.item()

        # Gradient clipping
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)

        # Update generator
        self.optimizer.step()

        # Update EMA
        if self.ema_model is not None:
            self._update_ema()

        return metrics

    def _update_ema(self) -> None:
        """Update EMA model parameters."""
        with torch.no_grad():
            for ema_param, model_param in zip(
                self.ema_model.parameters(), self.model.parameters()
            ):
                ema_param.data.mul_(self.ema_decay).add_(
                    model_param.data, alpha=1 - self.ema_decay
                )

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> tp.Dict[str, float]:
        """Evaluate model on a dataset.

        Computes reconstruction metrics (L1, SI-SNR) on the evaluation set.

        Args:
            dataloader: Evaluation data loader.

        Returns:
            Dictionary of averaged metrics.
        """
        model = self.ema_model if self.ema_model is not None else self.model
        model.eval()

        total_metrics: tp.Dict[str, float] = {}
        n_batches = 0

        sisnr_fn = SISNR(sample_rate=self.cfg["model"]["sample_rate"])
        l1_fn = nn.L1Loss()

        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            y = batch.to(self.device)

            y_pred, q_result = model(y)

            min_len = min(y.shape[-1], y_pred.shape[-1])
            y = y[..., :min_len]
            y_pred = y_pred[..., :min_len]

            total_metrics["eval_l1"] = total_metrics.get("eval_l1", 0.0) + l1_fn(y_pred, y).item()
            total_metrics["eval_sisnr"] = total_metrics.get("eval_sisnr", 0.0) + sisnr_fn(y_pred, y).item()
            n_batches += 1

        if n_batches > 0:
            for k in total_metrics:
                total_metrics[k] /= n_batches

        return total_metrics

    def train(
        self,
        train_loader: DataLoader,
        valid_loader: tp.Optional[DataLoader] = None,
        output_dir: str = "./outputs",
    ) -> None:
        """Run the full training loop.

        Args:
            train_loader: Training data loader.
            valid_loader: Optional validation data loader.
            output_dir: Directory for checkpoints and logs.
        """
        train_cfg = self.cfg.get("training", {})
        n_epochs = train_cfg.get("epochs", 200)
        updates_per_epoch = train_cfg.get("updates_per_epoch", 2000)
        log_every = self.cfg.get("logging", {}).get("log_every", 10)
        eval_every = self.cfg.get("evaluation", {}).get("every", 10)
        save_every = self.cfg.get("checkpoint", {}).get("save_every", 10)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Starting training: %d epochs, %d updates/epoch", n_epochs, updates_per_epoch)

        best_eval_loss = float("inf")

        for epoch in range(self.epoch, n_epochs):
            self.epoch = epoch
            self.rng.manual_seed(1234 + epoch)

            # Set epoch on dataset if supported
            if hasattr(train_loader.dataset, "start_epoch"):
                train_loader.dataset.start_epoch(epoch)

            epoch_metrics: tp.Dict[str, float] = {}
            epoch_start = time.time()

            train_iter = iter(train_loader)
            for step in range(updates_per_epoch):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                if isinstance(batch, (list, tuple)):
                    batch = batch[0]

                step_metrics = self.run_step(step, batch)

                # Accumulate metrics
                for k, v in step_metrics.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                # Log periodically
                if (step + 1) % log_every == 0:
                    avg_metrics = {k: v / (step + 1) for k, v in epoch_metrics.items()}
                    metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in sorted(avg_metrics.items()))
                    logger.info("Epoch %d | Step %d/%d | %s", epoch, step + 1, updates_per_epoch, metrics_str)

            # Epoch summary
            epoch_time = time.time() - epoch_start
            avg_metrics = {k: v / updates_per_epoch for k, v in epoch_metrics.items()}
            metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in sorted(avg_metrics.items()))
            logger.info("Epoch %d completed in %.1fs | %s", epoch, epoch_time, metrics_str)

            # Evaluate
            if valid_loader is not None and (epoch + 1) % eval_every == 0:
                eval_metrics = self.evaluate(valid_loader)
                eval_str = " | ".join(f"{k}: {v:.4f}" for k, v in sorted(eval_metrics.items()))
                logger.info("Evaluation | %s", eval_str)

                eval_loss = eval_metrics.get("eval_l1", float("inf"))
                if eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    self.save(output_path / "best.pt")
                    logger.info("New best model saved (eval_l1=%.4f)", eval_loss)

            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                self.save(output_path / f"epoch_{epoch:04d}.pt")

        # Final save
        self.save(output_path / "last.pt")
        logger.info("Training complete. Best eval_l1: %.4f", best_eval_loss)

    def save(self, path: tp.Union[str, Path]) -> None:
        """Save training checkpoint.

        Args:
            path: Output checkpoint file path.
        """
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": self.epoch,
            "cfg": self.cfg,
        }
        if self.ema_model is not None:
            state["ema_model"] = self.ema_model.state_dict()

        # Save discriminator states
        for name, adv_loss in self.adv_losses.items():
            state[f"disc_{name}"] = adv_loss.adversary.state_dict()
            state[f"disc_opt_{name}"] = adv_loss.optimizer.state_dict()

        save_checkpoint(state, path)

    def load(self, path: tp.Union[str, Path]) -> None:
        """Load training checkpoint.

        Args:
            path: Checkpoint file path.
        """
        state = load_checkpoint(path, device=self.device)

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epoch = state.get("epoch", 0)

        if self.ema_model is not None and "ema_model" in state:
            self.ema_model.load_state_dict(state["ema_model"])

        for name, adv_loss in self.adv_losses.items():
            if f"disc_{name}" in state:
                adv_loss.adversary.load_state_dict(state[f"disc_{name}"])
            if f"disc_opt_{name}" in state:
                adv_loss.optimizer.load_state_dict(state[f"disc_opt_{name}"])

        logger.info("Loaded checkpoint from %s (epoch %d)", path, self.epoch)
