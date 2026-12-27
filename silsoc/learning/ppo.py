"""Per-agent recurrent PPO, batched over the agents of one brain bucket (handoff 5.1).

Every agent learns ONLY from its own experience with its own weights and its own Adam
state. A batch of n agents is n independent updates computed together:
  - the loss is a SUM of per-agent mean losses, so agent i's gradient depends only on
    agent i's data and weights;
  - gradient clipping and Adam are applied per agent (per row).
So an agent's update is the same whoever else is in the batch (tested).

Rewards are scaled by (1 - gamma) so values stay O(1) (alive = 1 per tick is worth
~1/(1-gamma) = 1000 unscaled). Only ratios of reward weights matter anyway, because
advantages are normalised per agent and per chunk.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from silsoc.brains.batched import action_logp, conflict_of, forward_sequence, pair_mode_of
from silsoc.brains.flops import BrainSpec


@dataclass(frozen=True)
class PPOConfig:
    steps: int = 128          # recurrent chunk length T (5.1: 64 to 128)
    epochs: int = 4           # passes over each chunk (5.1: ~4)
    gamma: float = 0.999      # per TICK (5.1); a step spanning k ticks discounts gamma**k
    lam: float = 0.95         # GAE lambda per decision
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    max_batch: int = 16       # agents per update batch (= largest update graph)
    piece: int = 16           # stored-state training: pieces of this many steps run in parallel
    round_ticks: int = 16     # paid updates are applied together every this many ticks


def gae(rew: torch.Tensor, disc: torch.Tensor, value: torch.Tensor, boot: torch.Tensor,
        lam: float, done: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation for a semi-MDP. All [n, T] except boot [n].
    disc[t] = gamma ** (ticks between decision t and t+1). Returns (advantage, return)."""
    n, T = rew.shape
    nonterm = torch.ones_like(rew) if done is None else 1.0 - done
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(boot)
    next_v = boot
    for t in range(T - 1, -1, -1):
        g = disc[:, t] * nonterm[:, t]
        delta = rew[:, t] + g * next_v - value[:, t]
        last = delta + g * lam * last
        adv[:, t] = last
        next_v = value[:, t]
    return adv, adv + value


def ppo_update(spec: BrainSpec, P: dict[str, torch.Tensor], adam_m: dict[str, torch.Tensor],
               adam_v: dict[str, torch.Tensor], adam_t: torch.Tensor, lr: torch.Tensor,
               batch: dict[str, torch.Tensor], cfg: PPOConfig) -> dict[str, torch.Tensor]:
    """Update n agents; returns new tensors (inputs are not modified).
    P, adam_m, adam_v: dicts of [n, ...]; adam_t, lr: [n]; batch tensors [n, T, ...]
    (rew already scaled) and batch["hs"] [n, T/piece, H], the stored hidden state at
    each piece start. Returns {"P", "adam_m", "adam_v", "adam_t", stats...}."""
    n, T = batch["obs"].shape[:2]
    pc = cfg.piece
    npc = T // pc
    mask = batch["mask"].bool()
    acts_flat = {k: batch[k].reshape(-1).long() for k in ("verb", "target", "item", "qty")}
    mask_flat = mask.reshape(n * T, -1)
    pair_flat = pair_mode_of(batch["obs"]).reshape(n * T)
    conflict_flat = conflict_of(batch["obs"]).reshape(n * T)
    done = batch.get("done")
    if batch["hs"].shape[1] != npc:
        raise ValueError("batch['hs'] must hold one stored state per piece")

    with torch.no_grad():
        adv, ret = gae(batch["rew"], batch["disc"], batch["value"], batch["boot"], cfg.lam, done)
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)

    W = {k: v.detach().clone().requires_grad_(True) for k, v in P.items()}
    m = {k: v.clone() for k, v in adam_m.items()}
    v2 = {k: v.clone() for k, v in adam_v.items()}
    t = adam_t.clone()
    stats = {}
    for _ in range(cfg.epochs):
        # the npc pieces of each agent run as rows sharing that agent's weights
        o, _ = forward_sequence(spec, W, batch["obs"], mask, batch["hs"], done)
        flat = {k: x.reshape(n * T, *x.shape[2:]) for k, x in o.items()}
        lp, ent = action_logp(flat, mask_flat, acts_flat, pair_flat, conflict_flat)
        lp, ent = lp.reshape(n, -1), ent.reshape(n, -1)
        ratio = torch.exp(lp - batch["logp"])
        pg = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean(1)
        vl = (o["value"] - ret).pow(2).mean(1)
        loss_i = pg + cfg.vf_coef * vl - cfg.ent_coef * ent.mean(1)      # [n], per agent
        grads = torch.autograd.grad(loss_i.sum(), list(W.values()))

        with torch.no_grad():
            sq = sum(g.reshape(n, -1).pow(2).sum(1) for g in grads)
            scale = (cfg.max_grad_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)   # per agent
            t = t + 1
            bc1 = 1 - cfg.beta1 ** t
            bc2 = 1 - cfg.beta2 ** t
            for (k, w), g in zip(W.items(), grads):
                shp = (n,) + (1,) * (g.dim() - 1)
                g = g * scale.view(shp)
                m[k] = cfg.beta1 * m[k] + (1 - cfg.beta1) * g
                v2[k] = cfg.beta2 * v2[k] + (1 - cfg.beta2) * g * g
                step = (m[k] / bc1.view(shp)) / ((v2[k] / bc2.view(shp)).sqrt() + cfg.eps)
                w.sub_(lr.view(shp) * step)
            stats = {
                "pg_loss": pg.detach(), "v_loss": vl.detach(), "entropy": ent.mean(1).detach(),
                "approx_kl": (batch["logp"] - lp).mean(1).detach(),
                "clip_frac": ((ratio - 1).abs() > cfg.clip).float().mean(1),
            }
    return {"P": {k: w.detach() for k, w in W.items()}, "adam_m": m, "adam_v": v2,
            "adam_t": t, **stats}


# ---- speed fix 1: the whole update as one CUDA graph --------------------------------------

# Update graphs exist for these padded batch sizes. Capped at 16 (memory fix): a recorded
# graph keeps its training activations for good, and batch-64 graphs for all brain sizes
# needed 10.3 GB on an 8.55 GB card (Windows then silently spills to system RAM, ~30x
# slower). Larger rounds replay the 16-agent graph several times.
BATCH_SIZES = (1, 4, 16)


def padded_size(n: int) -> int:
    for s in BATCH_SIZES:
        if n <= s:
            return s
    raise ValueError(f"batch of {n} exceeds {BATCH_SIZES[-1]}")


class UpdateGraph:
    """ppo_update for a fixed (spec, batch size), recorded once as a CUDA graph and
    replayed: forward, backward, per-agent clipping and Adam with no Python per op.
    Inputs are copied into static tensors; outputs are static tensors, valid until the
    next replay of any graph sharing the memory pool (copy them out immediately).
    Padding rows (zero weights, only the self row unmasked, zero data) are harmless:
    each agent's update is independent of the batch (tested), so real rows are exact."""

    def __init__(self, spec: BrainSpec, n: int, cfg: PPOConfig, shapes: dict, device,
                 pool=None) -> None:
        self.spec, self.n, self.cfg = spec, n, cfg
        self.static_P = {k: torch.zeros((n, *s), device=device) for k, s in shapes.items()}
        self.static_m = {k: torch.zeros((n, *s), device=device) for k, s in shapes.items()}
        self.static_v = {k: torch.zeros((n, *s), device=device) for k, s in shapes.items()}
        self.static_t = torch.zeros(n, device=device)
        self.static_lr = torch.zeros(n, device=device)
        self.static_batch = dummy_batch(spec, n, cfg, device)
        args = (spec, self.static_P, self.static_m, self.static_v, self.static_t,
                self.static_lr, self.static_batch, cfg)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(2):
                ppo_update(*args)
        torch.cuda.current_stream(device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.out = ppo_update(*args)

    def run(self, P, m, v, t, lr, batch) -> dict:
        for k in self.static_P:
            self.static_P[k].copy_(P[k])
            self.static_m[k].copy_(m[k])
            self.static_v[k].copy_(v[k])
        self.static_t.copy_(t)
        self.static_lr.copy_(lr)
        for k, x in batch.items():
            self.static_batch[k].copy_(x)
        self.graph.replay()
        return self.out


def dummy_batch(spec: BrainSpec, n: int, cfg: PPOConfig, device) -> dict[str, torch.Tensor]:
    """A harmless batch: zero data, only the self row unmasked (also used as padding)."""
    from silsoc import _core
    L = _core.obs_layout
    T, E, F = cfg.steps, L.kEntities, L.kFeatures
    mask = torch.zeros((n, T, E), dtype=torch.uint8, device=device)
    mask[:, :, L.kSelf] = 1
    b = {"obs": torch.zeros((n, T, E, F), device=device), "mask": mask,
         "hs": torch.zeros((n, T // cfg.piece, spec.hidden), device=device),
         "boot": torch.zeros(n, device=device)}
    for k in ("logp", "value", "rew", "disc"):
        b[k] = torch.zeros((n, T), device=device)
    for k in ("verb", "target", "item", "qty"):
        b[k] = torch.zeros((n, T), dtype=torch.int16, device=device)
    return b
