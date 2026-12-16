from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from torch.optim import Optimizer


if TYPE_CHECKING:
    from source.config import TrainingConfig


class CosineLRScheduler:
    """
    Linear warmup and cosine decay indexed by accepted optimizer updates.
    """

    def __init__(self, args: TrainingConfig, optimizer: Optimizer) -> None:
        """
        Args:
            args (TrainingConfig): Validated epoch budget, warmup fraction and learning rates.
            optimizer (Optimizer): AdamW optimizer with a single parameter group.
        """
        self.optimizer = optimizer
        self.total_updates = args.num_epochs * args.iter_per_epoch
        self.warmup_updates = int(self.total_updates * args.warmup_ratio)
        self.warmup_lr = float(args.warmup_lr)
        self.min_lr = float(args.min_lr)
        self.base_lr = float(optimizer.param_groups[0]["lr"])
        # Keep the original per-group arithmetic so resumed rates round identically.
        self.start_lr = self.warmup_lr * self.base_lr / self.base_lr
        self.end_lr = self.min_lr * self.base_lr / self.base_lr
        self.last_update = 0
        self._apply_update(0)

    def _apply_update(self, num_updates: int) -> None:
        """
        Apply the scheduled learning rates to optimizer groups.

        Args:
            num_updates (int): Number of completed optimizer updates in [0, total_updates].
        """
        if self.warmup_updates and num_updates <= self.warmup_updates:
            progress = num_updates / self.warmup_updates
            rate = self.start_lr + (self.base_lr - self.start_lr) * progress
        else:
            completed = num_updates - self.warmup_updates
            progress = completed / (self.total_updates - self.warmup_updates)
            multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
            rate = self.end_lr + (self.base_lr - self.end_lr) * multiplier
        self.optimizer.param_groups[0]["lr"] = rate

    def step(self) -> None:
        """Advance the schedule after an accepted optimizer update."""
        self.last_update += 1
        self._apply_update(self.last_update)

    def state_dict(self) -> dict[str, Any]:
        """
        Serialize the schedule configuration and progress.

        Returns:
            dict[str, int | float | str | list[float] | dict]: Schedule settings, base learning rates,
                and last accepted-update count.
        """
        return {
            "schedule_name": "cosine",
            "total_updates": self.total_updates,
            "warmup_updates": self.warmup_updates,
            "warmup_lr": self.warmup_lr,
            "min_lr": self.min_lr,
            "base_lrs": [self.base_lr],
            "last_update": self.last_update,
            "extra_state": {},
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """
        Restore progress after checking the schedule configuration.

        Args:
            state_dict (Mapping[str, int | float | str | list[float] | dict]): State returned by this scheduler's
                state_dict method.
        """
        expected = self.state_dict()
        changed = [
            key
            for key, value in expected.items()
            if key != "last_update" and state_dict.get(key) != value
        ]
        if changed:
            raise ValueError(f"Incompatible scheduler state: {changed}")
        update = state_dict.get("last_update")
        if type(update) is not int or not 0 <= update <= self.total_updates:
            raise ValueError("Saved update count is outside the schedule")
        self.last_update = update
        self._apply_update(update)
