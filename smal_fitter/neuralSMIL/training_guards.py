"""Guards shared by the single-view and the multi-view trainer.

``step_if_finite`` drops an optimizer step whose gradients are not finite instead of writing NaN into every weight.
``update_skip_streak`` counts such steps in a row and raises ``TrainingDiverged`` once a run has clearly diverged.
``grad_norm_stats`` and ``grad_norm_summary`` report the pre-clip gradient norms of the steps taken in an epoch.
``save_atomically`` writes a checkpoint so that a save cut short never leaves a truncated file under its name.
"""

import contextlib
import os
from typing import Optional

import torch


def step_if_finite(model, optimizer, clip_norm: float, grad_norms: Optional[list] = None) -> bool:
    """Clip and take the optimizer step only if the gradients are finite; otherwise drop them.

    One non-finite gradient would otherwise turn every weight into NaN (clip_grad_norm_ rescales by the NaN norm).
    Under DDP the gradients are already all-reduced here (every mini-batch syncs, see train_epoch), so every rank
    sees the same norm and takes the same branch. Returns True when the step was taken. A finite pre-clip gradient
    norm is appended to grad_norms when given.
    """
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return False
    if clip_norm and clip_norm > 0:
        norm = torch.nn.utils.clip_grad_norm_(params, clip_norm)
    else:
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in params]))
    if torch.isfinite(norm):
        if grad_norms is not None:
            grad_norms.append(norm.item())
        optimizer.step()
        return True
    optimizer.zero_grad(set_to_none=True)
    return False


# Optimizer steps in a row that may be skipped for non-finite gradients before the run stops. Once a run has diverged,
# every forward pass overflows: the weights stop changing, and the run only burns GPU time and writes checkpoints of
# the frozen weights. Run 5444996 skipped every step for 10 epochs on 16 GPUs; healthy runs have not skipped a step.
MAX_CONSECUTIVE_SKIPPED_STEPS = 20


class TrainingDiverged(RuntimeError):
    """Every one of the last MAX_CONSECUTIVE_SKIPPED_STEPS optimizer steps was skipped for non-finite gradients."""


def update_skip_streak(streak: int, step_taken: bool, epoch: int, batch_idx: int) -> int:
    """The number of consecutive skipped optimizer steps after this step (0 once a step is taken; the caller carries
    it across epochs). Raises TrainingDiverged when it reaches MAX_CONSECUTIVE_SKIPPED_STEPS. Under DDP every rank
    takes the same branch of step_if_finite, so every rank raises at the same step. Mixed precision is not covered
    (GradScaler skips such steps itself); the CLAIX configs train in fp32."""
    if step_taken:
        return 0
    streak += 1
    if streak >= MAX_CONSECUTIVE_SKIPPED_STEPS:
        raise TrainingDiverged(
            f"Training diverged: {streak} optimizer steps in a row were skipped because the gradients were not finite"
            f" (epoch {epoch}, mini-batch {batch_idx}). Stopping instead of training on frozen weights. Restart from a"
            " checkpoint_epoch_*.pth written before the divergence, usually with a lower learning rate. Checkpoints"
            " written since the skipping began hold the frozen weights, and so may best_model.pth if the run was"
            " resumed since then."
        )
    return streak


def grad_norm_stats(grad_norms: list, clip_norm: float) -> dict:
    """An epoch's pre-clip gradient norms (one per step taken, see step_if_finite) as the trainers report them:
    their count, mean and max, and how many exceeded clip_norm. Spikes before a divergence show up here first."""
    return {
        "grad_norm_steps": len(grad_norms),
        "grad_norm_mean": sum(grad_norms) / len(grad_norms) if grad_norms else float("nan"),
        "grad_norm_max": max(grad_norms, default=float("nan")),
        "clipped_steps": sum(n > clip_norm for n in grad_norms) if clip_norm and clip_norm > 0 else 0,
    }


def grad_norm_summary(stats: dict) -> str:
    """The epoch-summary line for grad_norm_stats (both trainers print it, so log watchers match one format)."""
    return (
        f"Grad norm (pre-clip): mean {stats['grad_norm_mean']:.3g}, max {stats['grad_norm_max']:.3g};"
        f" {stats['clipped_steps']} of {stats['grad_norm_steps']} steps clipped"
    )


def save_atomically(obj, path) -> None:
    """torch.save(obj, path) through a temporary file in the same directory that is renamed into place.

    torch.save writes in place, so a save cut short (the job's wall-clock limit, a full disk, an error) left a
    truncated file under the final name. A truncated final_model.pth tells the CLAIX chain that the run has finished,
    and a truncated best_model.pth has replaced the good one. Here path holds either the complete new file or what
    was there before. The data is flushed to disk before the rename, so that this also holds when the node fails.

    The temporary file is path with its extension replaced by .tmp (final_model.pth -> final_model.tmp): torch.save
    names the folder inside the archive after the file's stem, so the file is byte for byte what a direct save
    wrote. A save that is killed leaves the .tmp file behind, which the next save of path replaces.
    """
    path = os.fspath(path)
    stem, extension = os.path.splitext(path)
    tmp = f"{stem}.tmp" if extension != ".tmp" else f"{path}.tmp"
    try:
        torch.save(obj, tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
