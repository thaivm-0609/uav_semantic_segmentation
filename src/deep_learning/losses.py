"""Segmentation losses for imbalanced aerial classes."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multi-class Dice loss, averaged over classes.

    Pixels whose target equals ``ignore_index`` or falls outside
    ``0 .. C-1`` are removed from both the prediction and the one-hot target
    before the overlap is computed.
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = 255) -> None:
        """Create the loss.

        Args:
            smooth: Additive constant that keeps the Dice ratio defined when
                a class is absent from the batch.
            ignore_index: Target id that does not contribute to the loss.
        """
        super().__init__()
        self.smooth = float(smooth)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute ``1 - mean Dice``.

        Args:
            logits: Raw network output ``(N, C, H, W)``.
            target: Integer mask ``(N, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        num_classes = logits.shape[1]
        invalid = (target < 0) | (target >= num_classes) | (target == self.ignore_index)
        safe_target = target.clone()
        safe_target[invalid] = 0
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(safe_target, num_classes).permute(0, 3, 1, 2).float()
        valid = (~invalid).unsqueeze(1).float()
        probabilities = probabilities * valid
        one_hot = one_hot * valid
        dimensions = (0, 2, 3)
        intersection = torch.sum(probabilities * one_hot, dim=dimensions)
        cardinality = torch.sum(probabilities + one_hot, dim=dimensions)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Weighted sum of cross-entropy and Dice loss.

    Cross-entropy keeps per-pixel calibration. Dice counteracts the large
    background / clutter regions typical of UAV frames.
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = 255,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Create the combined criterion.

        Args:
            ce_weight: Multiplier of the cross-entropy term.
            dice_weight: Multiplier of the Dice term.
            ignore_index: Target id ignored by both terms.
            class_weights: Optional per-class weights for cross-entropy,
                shape ``(C,)``.
        """
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=self.ignore_index,
        )
        self.dice = DiceLoss(ignore_index=self.ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the weighted sum.

        Args:
            logits: Raw network output ``(N, C, H, W)``.
            target: Integer mask ``(N, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        num_classes = logits.shape[1]
        ce_target = target.clone()
        invalid = (ce_target < 0) | ((ce_target >= num_classes) & (ce_target != self.ignore_index))
        ce_target[invalid] = self.ignore_index
        loss = logits.new_zeros(())
        if self.ce_weight != 0.0:
            loss = loss + self.ce_weight * self.cross_entropy(logits, ce_target)
        if self.dice_weight != 0.0:
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss
