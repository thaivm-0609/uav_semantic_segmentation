"""Training and validation loop for the dense prediction networks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.deep_learning.losses import CombinedLoss
from src.deep_learning.unet_model import build_model
from src.evaluation.metrics import confusion_matrix, scores_from_confusion
from src.preprocessing.transforms import build_transforms, numpy_to_tensors

logger = logging.getLogger("uavseg.trainer")


def build_optimizer(model: torch.nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    """Create the optimizer named in ``deep_learning.optimizer``.

    Args:
        model: Network to optimize.
        config: Full experiment configuration.

    Returns:
        Adam, AdamW, or SGD.

    Raises:
        ValueError: If the optimizer name is unknown.
    """
    spec = config["deep_learning"]
    name = str(spec.get("optimizer", "adam")).lower()
    learning_rate = float(spec["learning_rate"])
    weight_decay = float(spec.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{name}'.")


def predict_mask(
    model: torch.nn.Module,
    image_rgb: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Run one RGB image through the network and upsample the mask.

    Args:
        model: Trained segmentation network.
        image_rgb: uint8 RGB image.
        config: Experiment configuration used to rebuild the eval transform.
        device: Torch device.

    Returns:
        int64 class-index mask at the original image resolution.
    """
    import cv2

    transform = build_transforms(config, train=False)
    dummy = np.zeros(image_rgb.shape[:2], dtype=np.int64)
    transformed = transform(image=image_rgb, mask=dummy)
    tensor, _ = numpy_to_tensors(transformed["image"], transformed["mask"])
    model.eval()
    with torch.inference_mode():
        logits = model(tensor.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    full = cv2.resize(
        prediction,
        (image_rgb.shape[1], image_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return full.astype(np.int64)


class Trainer:
    """Fit a segmentation model and keep the checkpoint with the best val mIoU."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: Dict[str, Any],
        device: torch.device,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> None:
        """Wire the model, loss, optimizer, and data loaders.

        Args:
            model: Network from :func:`build_model`.
            config: Full experiment configuration.
            device: Training device.
            train_loader: Augmented training loader.
            val_loader: Deterministic validation loader.
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        spec = config["deep_learning"]
        loss_cfg = spec["loss"]
        self.criterion = CombinedLoss(
            ce_weight=float(loss_cfg["ce_weight"]),
            dice_weight=float(loss_cfg["dice_weight"]),
            ignore_index=int(config["classes"]["ignore_index"]),
        )
        self.optimizer = build_optimizer(self.model, config)
        epochs = int(spec["epochs"])
        if str(spec.get("scheduler", "cosine")).lower() == "cosine":
            self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = (
                torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(epochs, 1))
            )
        else:
            self.scheduler = None
        self.use_amp = bool(spec.get("amp", True)) and device.type == "cuda"
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        except (TypeError, AttributeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.num_classes = int(config["classes"]["num_classes"])
        self.ignore_index = int(config["classes"]["ignore_index"])
        self.grad_clip = float(spec.get("grad_clip", 0.0))
        self.best_miou = -1.0
        self.best_path = Path(spec["checkpoint_path"])

    def _train_one_epoch(self) -> float:
        """Run one optimization epoch.

        Returns:
            Mean training loss.
        """
        self.model.train()
        total_loss = 0.0
        total_items = 0
        progress = tqdm(self.train_loader, desc="train", leave=False)
        for images, masks in progress:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            try:
                autocast_cm = torch.autocast(device_type=self.device.type, enabled=self.use_amp)
            except TypeError:
                autocast_cm = torch.cuda.amp.autocast(enabled=self.use_amp)
            with autocast_cm:
                logits = self.model(images)
            # Dice/CE in fp32. fp16 logits from autocast are already non-finite on TU116,
            # so amp must stay off for this GPU; the cast still protects the loss math.
            loss = self.criterion(logits.float(), masks)
            if not torch.isfinite(loss):
                logger.warning(
                    "Non-finite loss (value=%s). Skipping this batch. "
                    "On a GTX 1660 Super set deep_learning.amp: false.",
                    loss.detach(),
                )
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            batch_size = images.shape[0]
            total_loss += float(loss.detach()) * batch_size
            total_items += batch_size
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        return total_loss / max(total_items, 1)

    @torch.inference_mode()
    def validate(self) -> Dict[str, object]:
        """Compute validation loss and segmentation scores.

        Returns:
            Score dictionary from :func:`scores_from_confusion` plus ``loss``.
        """
        self.model.eval()
        matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        total_loss = 0.0
        total_items = 0
        for images, masks in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            logits = self.model(images)
            loss = self.criterion(logits, masks)
            prediction = logits.argmax(dim=1).detach().cpu().numpy()
            matrix += confusion_matrix(
                prediction,
                masks.detach().cpu().numpy(),
                self.num_classes,
                self.ignore_index,
            )
            batch_size = images.shape[0]
            total_loss += float(loss.detach()) * batch_size
            total_items += batch_size
        scores = scores_from_confusion(matrix, self.config["classes"]["names"])
        scores["loss"] = total_loss / max(total_items, 1)
        scores["confusion"] = matrix
        return scores

    def _save(self, path: Path, epoch: int, miou: float) -> None:
        """Write a checkpoint dictionary.

        Args:
            path: Destination file.
            epoch: 1-based epoch index.
            miou: Validation mIoU stored next to the weights.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "epoch": epoch,
                "miou": miou,
                "model_name": self.config["deep_learning"]["model"],
                "num_classes": self.num_classes,
            },
            path,
        )

    def fit(self) -> Dict[str, list]:
        """Train until the configured epoch count or early stopping.

        TensorBoard logs are written when ``use_tensorboard`` is true.
        WandB is used only when ``use_wandb`` is true and the package imports.

        Returns:
            History with ``train_loss``, ``val_loss``, and ``val_miou``.
        """
        spec = self.config["deep_learning"]
        epochs = int(spec["epochs"])
        patience = int(spec.get("early_stopping_patience", 0))
        stale_epochs = 0
        history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_miou": []}
        writer = self._start_tensorboard() if spec.get("use_tensorboard", False) else None
        wandb_run = self._start_wandb() if spec.get("use_wandb", False) else None

        try:
            for epoch in range(1, epochs + 1):
                train_loss = self._train_one_epoch()
                scores = self.validate()
                if self.scheduler is not None:
                    self.scheduler.step()
                val_loss = float(scores["loss"])
                val_miou = float(scores["miou"])
                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                history["val_miou"].append(val_miou)
                learning_rate = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_mIoU=%.4f | lr=%.6f",
                    epoch,
                    epochs,
                    train_loss,
                    val_loss,
                    val_miou,
                    learning_rate,
                )
                if writer is not None:
                    writer.add_scalar("loss/train", train_loss, epoch)
                    writer.add_scalar("loss/val", val_loss, epoch)
                    writer.add_scalar("miou/val", val_miou, epoch)
                    writer.add_scalar("lr", learning_rate, epoch)
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_miou": val_miou,
                            "lr": learning_rate,
                        }
                    )
                self._save(self.best_path.with_name(self.best_path.stem + "_last.pth"), epoch, val_miou)
                if val_miou > self.best_miou + 1e-4:
                    self.best_miou = val_miou
                    stale_epochs = 0
                    self._save(self.best_path, epoch, val_miou)
                    logger.info("Saved best checkpoint (mIoU=%.4f) to %s", val_miou, self.best_path)
                else:
                    stale_epochs += 1
                    if patience > 0 and stale_epochs >= patience:
                        logger.info("Early stopping after %d epochs without mIoU improvement.", patience)
                        break
        finally:
            if writer is not None:
                writer.close()
            if wandb_run is not None:
                wandb_run.finish()
        return history

    def _start_tensorboard(self):
        """Open a TensorBoard writer under ``paths.log_dir``.

        Returns:
            A ``SummaryWriter``, or ``None`` when TensorBoard is not installed.
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("TensorBoard is not installed. Training will continue without it.")
            return None
        log_dir = Path(self.config["paths"]["log_dir"]) / "tensorboard"
        log_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(log_dir))

    def _start_wandb(self):
        """Start a WandB run when the optional dependency is installed.

        Returns:
            The WandB run, or ``None``.
        """
        try:
            import wandb
        except ImportError:
            logger.warning("wandb is not installed. Skip WandB logging or pip install wandb.")
            return None
        return wandb.init(
            project=self.config["deep_learning"].get("wandb_project", "uav-semantic-segmentation"),
            config=self.config,
        )


def load_model(checkpoint_path: str, config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Rebuild the configured architecture and load a checkpoint.

    Args:
        checkpoint_path: File produced by :class:`Trainer`.
        config: Experiment configuration. ``deep_learning.model`` must match
            the architecture that was trained.
        device: Device the weights are copied to.

    Returns:
        Model in evaluation mode.
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    logger.info(
        "Loaded %s from %s (epoch=%s, mIoU=%s)",
        checkpoint.get("model_name", config["deep_learning"]["model"]),
        checkpoint_path,
        checkpoint.get("epoch"),
        checkpoint.get("miou"),
    )
    return model
