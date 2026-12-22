"""Analytic FLOP and parameter counts for one brain (handoff 4.1: counted, not timed).

The counts follow the forward pass in silsoc.brains.batched exactly. A matrix multiply
of (m x k) by (k x n) costs 2*m*k*n FLOPs (one multiply + one add per term), the
convention PyTorch's FlopCounterMode uses, which the tests check against.
Elementwise work (biases, activations, softmax, GRU gates) is counted separately with
explicit per-element costs, so the total is a deterministic function of the brain
spec alone. Masked entities are still computed (the architecture runs on all rows),
so they are charged too.
"""

from __future__ import annotations

from dataclasses import dataclass

from silsoc import _core

L = _core.obs_layout

N_VERBS = int(L.Verb.Count.value)
N_ITEMS = 2
N_QTY = int(L.kQtyBins)
HIDDEN_SIZES = (64, 128, 256, 512)
MAX_DEPTH = 3

# Counted memory (like FLOPs: counted, not measured). While learning, every parameter
# holds 4 float32 values: weight, gradient and Adam's two moment estimates.
BYTES_PER_PARAM = 16
# World memory budget (Krish, 2026-12-22): the footprints of all living agents must fit
# in 5 GB, below the GPU's free memory (6.9 GB on the RTX 5050), so a real out-of-memory
# crash cannot happen. A birth whose brain would not fit fails (step 10); nobody is
# killed. Binds only for big brains: 500 x H256 = 2.3 GB fits, but an all-H512 world
# (15.5 MB each) tops out at ~323 agents. Will also count social memory and Records.
MEMORY_BUDGET_BYTES = 5_000_000_000


@dataclass(frozen=True)
class BrainSpec:
    hidden: int = 128   # GRU hidden size (heritable): 64, 128, 256, 512
    depth: int = 0      # extra GRU "thinking" steps on the same input (heritable): 0..3

    @property
    def embed(self) -> int:
        """Entity embedding width: 32 for the smallest brain, else 64 (5.2: 32 to 64)."""
        return 32 if self.hidden <= 64 else 64

    def __post_init__(self) -> None:
        if self.hidden not in HIDDEN_SIZES:
            raise ValueError(f"hidden must be one of {HIDDEN_SIZES}")
        if not 0 <= self.depth <= MAX_DEPTH:
            raise ValueError(f"depth must be in 0..{MAX_DEPTH}")


def matmul_flops(spec: BrainSpec) -> dict[str, int]:
    E, F = L.kEntities, L.kFeatures
    d, H = spec.embed, spec.hidden
    steps = 1 + spec.depth
    enc = E * (2 * F * d + 2 * d * d)                      # two linear layers per entity
    attn = steps * (2 * H * d + 2 * E * d + 2 * E * d)     # query, scores, weighted sum
    gru = steps * (2 * d * 3 * H + 2 * H * 3 * H)          # input and hidden projections
    heads = 2 * H * (N_VERBS + N_ITEMS + N_QTY + 1)        # verb, item, qty, value
    target = 2 * H * d + 2 * E * d                         # pointer query + row scores
    return {"encoder": enc, "attention": attn, "gru": gru, "heads": heads + target}


def elementwise_flops(spec: BrainSpec) -> int:
    E = L.kEntities
    d, H = spec.embed, spec.hidden
    steps = 1 + spec.depth
    enc = E * d * 3                         # bias + relu, second bias
    softmax = 5 * E                         # scale, max, exp, sum, divide
    gru = 3 * H * 2 + 3 * H * 4 + 4 * H     # gate biases/adds, 2 sigmoids + tanh (~4 each), blend
    heads = (N_VERBS + N_ITEMS + N_QTY + 1) + 5 * E
    return enc + steps * (softmax + gru) + heads


def decision_flops(spec: BrainSpec) -> int:
    """FLOPs one decision costs: what the agent pays from its compute share."""
    return sum(matmul_flops(spec).values()) + elementwise_flops(spec)


def param_count(spec: BrainSpec) -> int:
    E, F = L.kEntities, L.kFeatures
    d, H = spec.embed, spec.hidden
    enc = F * d + d + d * d + d
    attn = H * d
    gru = d * 3 * H + 3 * H + H * 3 * H + 3 * H
    heads = H * (N_VERBS + N_ITEMS + N_QTY + 1) + (N_VERBS + N_ITEMS + N_QTY + 1)
    target = H * d
    return enc + attn + gru + heads + target


def train_matmul_flops(spec: BrainSpec, steps: int, piece: int | None = None) -> int:
    """Matmul FLOPs of one forward + backward pass over a chunk of `steps` decisions,
    trained as pieces of `piece` steps (None: one piece), each starting from a stored
    hidden state that needs no gradient.
    Each matmul's backward costs two matmuls (gradient for each input), except:
    - the first encoder layer's input is the observation: only the weight gradient;
    - at each piece's first step, its stored h is a constant: no gradient for it
      through the attention query and the GRU hidden projection.
    Checked exactly against PyTorch's FlopCounterMode in the tests."""
    E, F = L.kEntities, L.kFeatures
    d, H = spec.embed, spec.hidden
    piece = steps if piece is None else piece
    if steps % piece:
        raise ValueError("steps must be a multiple of piece")
    fwd = sum(matmul_flops(spec).values())
    per_step = 3 * fwd - 2 * E * F * d
    return steps * per_step - (steps // piece) * (2 * H * d + 2 * H * 3 * H)


ADAM_FLOPS_PER_PARAM = 12   # m, v moving averages, bias correction, sqrt, divide, step


def update_flops(spec: BrainSpec, steps: int, epochs: int, piece: int | None = None) -> int:
    """FLOPs one PPO update costs: what the agent pays from its share (4.1: every
    learning update is paid). Matmuls exact; elementwise work charged at 3x the
    forward elementwise count (forward + ~2x backward), an approximation that is
    under 2% of the total."""
    per_epoch = train_matmul_flops(spec, steps, piece) + 3 * steps * elementwise_flops(spec)
    return epochs * (per_epoch + ADAM_FLOPS_PER_PARAM * param_count(spec))


def memory_bytes(spec: BrainSpec) -> int:
    """Counted memory one agent's brain occupies while learning."""
    return BYTES_PER_PARAM * param_count(spec)


def table() -> str:
    rows = ["hidden depth  params   FLOPs/decision  memory"]
    for H in HIDDEN_SIZES:
        for depth in (0, MAX_DEPTH):
            s = BrainSpec(H, depth)
            rows.append(f"{H:6d} {depth:5d} {param_count(s):8d} {decision_flops(s):12,d}"
                        f"  {memory_bytes(s) / 1e6:5.2f} MB")
    return "\n".join(rows)
