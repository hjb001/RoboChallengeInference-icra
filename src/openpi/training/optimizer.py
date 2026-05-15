import dataclasses
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import optax

import openpi.shared.array_typing as at


@runtime_checkable
class LRScheduleConfig(Protocol):
    def create(self) -> optax.Schedule: ...


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule(LRScheduleConfig):
    """Cosine decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6

    def create(self) -> optax.Schedule:
        return optax.warmup_cosine_decay_schedule(
            init_value=self.peak_lr / (self.warmup_steps + 1),
            peak_value=self.peak_lr,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            end_value=self.decay_lr,
        )


@dataclasses.dataclass(frozen=True)
class RsqrtDecaySchedule(LRScheduleConfig):
    """Inverse square root decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    timescale: float = 10_000

    def create(self) -> optax.Schedule:
        return optax.join_schedules(
            [
                optax.linear_schedule(
                    init_value=self.peak_lr / (self.warmup_steps + 1),
                    end_value=self.peak_lr,
                    transition_steps=self.warmup_steps,
                ),
                lambda step: self.peak_lr / jnp.sqrt((self.timescale + step) / self.timescale),
            ],
            [self.warmup_steps],
        )


@dataclasses.dataclass(frozen=True)
class WSDSSchedule(LRScheduleConfig):
    """Warmup-Stable-Decay-Simplified (WSD-S) schedule.

    The schedule cycles through stable (constant high LR) and decay phases.
    At each checkpoint step, the LR decays from peak_lr to min_lr, then jumps
    back to peak_lr for the next stable phase. This allows obtaining good
    intermediate checkpoints without prespecifying total compute.

    Args:
        warmup_steps: Number of linear warmup steps.
        peak_lr: Learning rate during stable phases.
        min_lr: Minimum learning rate at the end of each decay phase.
        checkpoint_steps: Steps at which to produce checkpoints (end of each decay).
            E.g., (12500, 25000, 50000) for checkpoints at 50B, 100B, 200B tokens.
        decay_fraction: Fraction of each segment spent decaying (default 0.1).
    """

    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    min_lr: float = 5e-6
    checkpoint_steps: tuple[int, ...] = (30_000,)
    decay_fraction: float = 0.1

    def create(self) -> optax.Schedule:
        warmup_steps = self.warmup_steps
        peak_lr = self.peak_lr
        min_lr = self.min_lr
        checkpoint_steps = sorted(self.checkpoint_steps)
        decay_fraction = self.decay_fraction

        # Precompute decay start/end for each segment.
        # Segment i: from prev_checkpoint to checkpoint_steps[i]
        # Decay starts at: prev + (1 - decay_fraction) * segment_length
        decay_regions: list[tuple[int, int]] = []
        prev = warmup_steps
        for cp in checkpoint_steps:
            segment_len = cp - prev
            decay_start = prev + int(segment_len * (1.0 - decay_fraction))
            decay_regions.append((decay_start, cp))
            prev = cp

        def schedule(step):
            # Warmup phase: linear from ~0 to peak_lr
            warmup_lr = jnp.where(
                step < warmup_steps,
                peak_lr * (step + 1) / (warmup_steps + 1),
                peak_lr,
            )

            # Start with peak_lr (stable phase)
            lr = warmup_lr

            # Apply decay regions: if step falls in a decay region, compute decayed LR
            for decay_start, decay_end in decay_regions:
                decay_len = decay_end - decay_start
                # Progress through decay: 0 at start, 1 at end
                t = jnp.clip((step - decay_start) / jnp.maximum(decay_len, 1), 0.0, 1.0)
                # Inverse proportional decay (Equation 8 from paper):
                # 1/lr = t/min_lr + (1-t)/peak_lr
                decayed_lr = 1.0 / (t / min_lr + (1.0 - t) / peak_lr)

                # Apply decay only when step is in [decay_start, decay_end)
                in_decay = (step >= decay_start) & (step < decay_end)
                lr = jnp.where(in_decay, decayed_lr, lr)

                # At the exact decay_end step, use min_lr
                lr = jnp.where(step == decay_end, min_lr, lr)

            return lr

        return schedule


@runtime_checkable
class OptimizerConfig(Protocol):
    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation: ...


@dataclasses.dataclass(frozen=True)
class AdamW(OptimizerConfig):
    """AdamW optimizer."""

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    # Changing this to 0 can cause out-of-memory errors for some reason, so we set it to a negligible value.
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        tx = optax.adamw(
            lr, b1=self.b1, b2=self.b2, eps=self.eps, weight_decay=self.weight_decay, mask=weight_decay_mask
        )

        return optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm), tx)


@dataclasses.dataclass(frozen=True)
class SGD(OptimizerConfig):
    """SGD optimizer."""

    lr: float = 5e-5
    momentum: float = 0.9
    nesterov: bool = False

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        assert weight_decay_mask is None, "Weight decay is not supported for SGD"
        return optax.sgd(lr, momentum=self.momentum, nesterov=self.nesterov)


def create_optimizer(
    optimizer: OptimizerConfig, lr_schedule: LRScheduleConfig, weight_decay_mask: at.PyTree | None = None
) -> optax.GradientTransformation:
    lr = lr_schedule.create()
    return optimizer.create(lr, weight_decay_mask=weight_decay_mask)
