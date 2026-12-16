import torch
import torch.nn.functional as F
from torch import nn


class SegmentationLoss(nn.Module):
    """Sum of foreground soft Dice loss and multiclass cross entropy."""

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            logits (torch.Tensor): Class logits shaped (B, K, D, H, W).
            target (torch.Tensor | tuple): Float32 one-hot labels (B, K, D, H, W), optionally paired with the
                corresponding int64 class map (B, D, H, W) produced by CUDA augmentation.

        Returns:
            torch.Tensor: Scalar sum of foreground Dice loss and cross entropy.
        """
        classes = None
        if isinstance(target, tuple):
            target, classes = target
        probabilities = torch.softmax(logits.float(), dim=1)
        axes = (0, 2, 3, 4)
        intersection = (probabilities * target).sum(axes)
        denominator = probabilities.sum(axes) + target.sum(axes)
        dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
        if classes is None:
            classes = target.argmax(dim=1)
        return (1.0 - dice[1:].mean()) + F.cross_entropy(logits, classes)
