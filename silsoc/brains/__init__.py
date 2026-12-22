"""Agents' brains: per-agent weights, batched on the GPU (handoff 5.1, 5.2)."""

import os

# Must be set before the first cuBLAS call for deterministic GPU matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from silsoc.brains.flops import BrainSpec, decision_flops, param_count  # noqa: E402
from silsoc.brains.pool import BrainPool  # noqa: E402


def configure_torch(threads: int = 2, deterministic: bool = True) -> None:
    """Process-wide torch settings for runs.
    threads: CPU threads for torch in the MAIN process (core layout: leave the other
    cores to the logger and null-model workers). deterministic: same seed + same trace
    -> same results, at a small speed cost."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 changes results vs float32
    torch.backends.cudnn.allow_tf32 = False


__all__ = ["BrainSpec", "BrainPool", "configure_torch", "decision_flops", "param_count"]
