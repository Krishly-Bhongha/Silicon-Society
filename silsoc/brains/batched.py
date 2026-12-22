"""Batched per-agent brains (handoff 5.1, 5.2).

Every agent has its OWN weights. Agents with the same BrainSpec live in one bucket
whose parameters are stacked along a leading agent axis, so the whole bucket runs as
one set of batched matrix multiplies (torch.bmm). There is no Python loop over agents
and no parameter sharing between agents.

Forward pass for one agent (n agents run in parallel):
  entities [E, F] --MLP--> embeddings [E, d]
  repeat (1 + depth) times:                       # "thinking" steps on the same input
      query from h -> attention over unmasked rows -> context [d]
      GRU(context, h) -> h
  heads from h: verb, item, qty logits, value; target logits = pointer(h) . embeddings
"""

from __future__ import annotations

import math

import numpy as np
import torch

from silsoc.brains.flops import N_ITEMS, N_QTY, N_VERBS, BrainSpec
from silsoc import _core

L = _core.obs_layout

# name -> shape given (F, d, H, E). Leading agent axis is added by the bucket.
def _param_shapes(spec: BrainSpec) -> dict[str, tuple[int, ...]]:
    F, d, H = L.kFeatures, spec.embed, spec.hidden
    return {
        "enc_w1": (F, d), "enc_b1": (d,),
        "enc_w2": (d, d), "enc_b2": (d,),
        "att_q": (H, d),
        "gru_wi": (d, 3 * H), "gru_bi": (3 * H,),
        "gru_wh": (H, 3 * H), "gru_bh": (3 * H,),
        "head_w": (H, N_VERBS + N_ITEMS + N_QTY + 1), "head_b": (N_VERBS + N_ITEMS + N_QTY + 1,),
        "tgt_q": (H, d),
    }


def init_params(spec: BrainSpec, seed: int) -> dict[str, torch.Tensor]:
    """One agent's fresh weights on CPU, deterministic in `seed`.
    Weights ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PyTorch's Linear default); biases 0."""
    g = torch.Generator().manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
    out = {}
    for name, shape in _param_shapes(spec).items():
        if len(shape) == 1:
            out[name] = torch.zeros(shape)
        else:
            bound = 1.0 / math.sqrt(shape[0])
            out[name] = (torch.rand(shape, generator=g) * 2 - 1) * bound
    return out


def forward(spec: BrainSpec, P: dict[str, torch.Tensor], obs: torch.Tensor, mask: torch.Tensor,
            h: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Batched forward over n agents.
    obs [n, E, F] float, mask [n, E] bool, h [n, H]; P[name] has a leading n axis.
    Returns (outputs, new h). Masked rows cannot influence anything: they are excluded
    from attention and from the target pointer."""
    H, d = spec.hidden, spec.embed
    scale = 1.0 / math.sqrt(d)
    e1 = torch.relu(torch.bmm(obs, P["enc_w1"]) + P["enc_b1"][:, None, :])
    emb = torch.bmm(e1, P["enc_w2"]) + P["enc_b2"][:, None, :]          # [n, E, d]
    emb_t = emb.transpose(1, 2)                                          # [n, d, E]
    neg = ~mask[:, None, :]                                              # [n, 1, E]

    for _ in range(1 + spec.depth):
        q = torch.bmm(h[:, None, :], P["att_q"])                         # [n, 1, d]
        s = (torch.bmm(q, emb_t) * scale).masked_fill(neg, float("-inf"))
        a = torch.softmax(s, dim=-1)                                     # self row always unmasked
        ctx = torch.bmm(a, emb)                                          # [n, 1, d]
        gi = torch.bmm(ctx, P["gru_wi"])[:, 0] + P["gru_bi"]             # [n, 3H]
        gh = torch.bmm(h[:, None, :], P["gru_wh"])[:, 0] + P["gru_bh"]
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        cand = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * cand + z * h

    out = torch.bmm(h[:, None, :], P["head_w"])[:, 0] + P["head_b"]
    tq = torch.bmm(h[:, None, :], P["tgt_q"])                            # [n, 1, d]
    tgt = (torch.bmm(tq, emb_t)[:, 0] * scale).masked_fill(~mask, float("-inf"))
    o = {
        "verb": out[:, :N_VERBS],
        "item": out[:, N_VERBS:N_VERBS + N_ITEMS],
        "qty": out[:, N_VERBS + N_ITEMS:N_VERBS + N_ITEMS + N_QTY],
        "value": out[:, -1],
        "target": tgt,                                                   # [n, E]
    }
    return o, h


# ---- action sampling (factored heads with verb-conditional masks) --------------------

V = L.Verb
_USES_QTY = {int(V.Harvest.value), int(V.Give.value), int(V.Maintain.value), int(V.Reclaim.value)}


def target_rows_for(verb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Rows a verb may point at: Move -> neighbour hosts, Give -> co-located agents."""
    E = mask.shape[1]
    rows = torch.arange(E, device=mask.device)
    nbr = (rows >= L.kNbr0) & (rows < L.kNbr0 + L.kMaxNbr)
    agt = (rows >= L.kAgent0) & (rows < L.kAgent0 + L.kMaxAgents)
    is_move = (verb == int(V.Move.value))[:, None]
    is_give = (verb == int(V.Give.value))[:, None]
    return mask & ((is_move & nbr) | (is_give & agt))


def _masked_logp(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    x = logits.masked_fill(~allowed, float("-inf"))
    has_any = allowed.any(dim=1, keepdim=True)
    x = torch.where(has_any, x, torch.zeros_like(x))  # no valid row: uniform dummy, logp unused
    return torch.log_softmax(x, dim=1)


def action_logp(o: dict[str, torch.Tensor], mask: torch.Tensor, acts: dict[str, torch.Tensor]):
    """Log-probability of given factored actions under the brain's outputs (torch, for
    PPO's re-evaluation in step 9). Only the parts an action uses contribute: target
    for Move/Give (when a valid row exists), item for Give, qty for verbs with an amount.
    Returns (log-prob, verb entropy)."""
    verb = acts["verb"]
    lp_verb = torch.log_softmax(o["verb"], dim=1)
    allowed = target_rows_for(verb, mask)
    lp_tgt = _masked_logp(o["target"], allowed)
    lp_item = torch.log_softmax(o["item"], dim=1)
    lp_qty = torch.log_softmax(o["qty"], dim=1)
    is_give = verb == int(V.Give.value)
    uses_qty = torch.zeros_like(is_give)
    for v in _USES_QTY:
        uses_qty |= verb == v
    zero = torch.zeros_like(lp_verb[:, 0])
    pick = lambda lp, a: lp.gather(1, a[:, None])[:, 0]  # noqa: E731
    logp = (pick(lp_verb, verb)
            + torch.where(allowed.any(dim=1), pick(lp_tgt, acts["target"]), zero)
            + torch.where(is_give, pick(lp_item, acts["item"]), zero)
            + torch.where(uses_qty, pick(lp_qty, acts["qty"]), zero))
    entropy = -(lp_verb.exp() * lp_verb).sum(1)
    return logp, entropy


# ---- packed outputs: one row per agent, so one device->host copy per bucket ----
_V, _I, _Q = N_VERBS, N_ITEMS, N_QTY
PACKED = {
    "verb": slice(0, _V),
    "item": slice(_V, _V + _I),
    "qty": slice(_V + _I, _V + _I + _Q),
    "value": _V + _I + _Q,
    "target": slice(_V + _I + _Q + 1, _V + _I + _Q + 1 + L.kEntities),
}
PACKED_WIDTH = _V + _I + _Q + 1 + L.kEntities


def pack_outputs(o: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([o["verb"], o["item"], o["qty"], o["value"][:, None], o["target"]], dim=1)


def _np_log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))


def _gumbel_argmax(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(logits.shape)
    with np.errstate(divide="ignore"):
        g = -np.log(-np.log(u))
    return np.argmax(logits + g, axis=1)


_ROWS = np.arange(L.kEntities)
_NBR_ROWS = (_ROWS >= L.kNbr0) & (_ROWS < L.kNbr0 + L.kMaxNbr)
_AGT_ROWS = (_ROWS >= L.kAgent0) & (_ROWS < L.kAgent0 + L.kMaxAgents)
_QTY_VERBS = np.array(sorted(_USES_QTY))


def sample_actions_np(packed: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    """Sample factored actions on the CPU from packed logits [k, PACKED_WIDTH].
    Gumbel-max sampling: argmax(logits + Gumbel noise) draws exactly from softmax(logits).
    Returns (actions dict of int arrays, log-prob, verb entropy, value); log-probs
    follow the same rules as action_logp (tested to agree)."""
    x = packed.astype(np.float64)
    lv = _np_log_softmax(x[:, PACKED["verb"]])
    verb = _gumbel_argmax(lv, rng)

    is_move = (verb == int(V.Move.value))[:, None]
    is_give_col = (verb == int(V.Give.value))[:, None]
    allowed = mask.astype(bool) & ((is_move & _NBR_ROWS) | (is_give_col & _AGT_ROWS))
    has = allowed.any(axis=1)
    tl = np.where(allowed, x[:, PACKED["target"]], -np.inf)
    tl = np.where(has[:, None], tl, 0.0)
    lt = _np_log_softmax(tl)
    target = _gumbel_argmax(lt, rng)

    li = _np_log_softmax(x[:, PACKED["item"]])
    item = _gumbel_argmax(li, rng)
    lq = _np_log_softmax(x[:, PACKED["qty"]])
    qty = _gumbel_argmax(lq, rng)

    k = np.arange(len(verb))
    is_give = verb == int(V.Give.value)
    uses_qty = np.isin(verb, _QTY_VERBS)
    logp = (lv[k, verb] + np.where(has, lt[k, target], 0.0)
            + np.where(is_give, li[k, item], 0.0) + np.where(uses_qty, lq[k, qty], 0.0))
    entropy = -(np.exp(lv) * lv).sum(axis=1)
    acts = {"verb": verb, "target": target, "item": item, "qty": qty}
    return acts, logp.astype(np.float32), entropy.astype(np.float32), x[:, PACKED["value"]].astype(np.float32)


class BrainBucket:
    """All agents sharing one BrainSpec. Rows are dense [0, n); removal swaps the last
    row into the hole, so the batch never has gaps."""

    def __init__(self, spec: BrainSpec, device: torch.device, capacity: int = 8) -> None:
        self.spec = spec
        self.device = device
        self.n = 0
        self.agents: list[int] = []          # row -> world agent slot
        self.P = {k: torch.zeros((capacity, *s), device=device) for k, s in _param_shapes(spec).items()}
        self.h = torch.zeros((capacity, spec.hidden), device=device)

    @property
    def capacity(self) -> int:
        return self.h.shape[0]

    def _grow(self) -> None:
        self._graph = None  # new tensors: the recorded graph points at the old ones
        cap = self.capacity * 2
        for k, t in self.P.items():
            nt = torch.zeros((cap, *t.shape[1:]), device=self.device)
            nt[: self.n] = t[: self.n]
            self.P[k] = nt
        nh = torch.zeros((cap, self.spec.hidden), device=self.device)
        nh[: self.n] = self.h[: self.n]
        self.h = nh

    def add(self, agent: int, params: dict[str, torch.Tensor], h: torch.Tensor | None = None) -> int:
        if self.n == self.capacity:
            self._grow()
        row = self.n
        for k, t in params.items():
            self.P[k][row] = t.to(self.device)
        self.h[row] = 0 if h is None else h.to(self.device)
        self.agents.append(agent)
        self.n += 1
        return row

    def remove(self, row: int) -> None:
        last = self.n - 1
        if row != last:
            for t in self.P.values():
                t[row] = t[last]
            self.h[row] = self.h[last]
            self.agents[row] = self.agents[last]
        for t in self.P.values():
            t[last] = 0
        self.h[last] = 0
        self.agents.pop()
        self.n -= 1

    def params(self) -> dict[str, torch.Tensor]:
        return {k: t[: self.n] for k, t in self.P.items()}

    def agent_params(self, row: int) -> dict[str, torch.Tensor]:
        return {k: t[row].clone() for k, t in self.P.items()}

    # ---- inference: one packed input copy, one launch, one packed output copy --------
    #
    # Input stage row = [obs (E*F) | mask (E) | decided (1)] as float32. On CUDA the whole
    # forward + hidden-state update is recorded once as a CUDA graph at the bucket's
    # CAPACITY (fixed shapes) and replayed each tick: ~35 kernel launches become one.
    # Padded rows (>= n) have zero weights and only the self row unmasked (no NaNs);
    # their outputs are never read. Re-recorded only when the bucket grows (new tensors).

    _EF = L.kEntities * L.kFeatures
    STAGE_WIDTH = _EF + L.kEntities + 1

    def _ensure_stage(self) -> None:
        cap = self.capacity
        if getattr(self, "_stage_np", None) is not None and self._stage_np.shape[0] == cap:
            return
        cuda = self.device.type == "cuda"
        # Host staging in PINNED memory on CUDA: copies from pinned memory are truly
        # asynchronous, so the CPU can queue every bucket without waiting for the GPU.
        # (Safe to reuse each tick: the pool synchronises once per tick after launching.)
        self._stage_host = torch.zeros((cap, self.STAGE_WIDTH), pin_memory=cuda)
        self._stage_np = self._stage_host.numpy()
        self._stage = torch.zeros((cap, self.STAGE_WIDTH), device=self.device)
        self._graph = None
        self._out = None
        if cuda:
            self._out_host = torch.empty((cap, PACKED_WIDTH), pin_memory=True)

    def _body(self) -> torch.Tensor:
        cap, EF, E = self.capacity, self._EF, L.kEntities
        st = self._stage
        obs = st[:, :EF].view(cap, E, L.kFeatures)
        mask = st[:, EF:EF + E] > 0.5
        dec = st[:, -1] > 0.5
        o, h_new = forward(self.spec, self.P, obs, mask, self.h)
        self.h.copy_(torch.where(dec[:, None], h_new, self.h))  # only deciders update
        return pack_outputs(o)

    def _capture(self) -> None:
        # Warm-up runs EXECUTE the body, including the hidden-state update. They must see
        # an idle stage (decided = 0 everywhere) or they would advance h before the first
        # real step. Real inputs are copied in only after recording.
        self._stage.zero_()
        self._stage[:, self._EF + L.kSelf] = 1.0
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._body()
        torch.cuda.current_stream(self.device).wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._out = self._body()

    @torch.no_grad()
    def launch(self, obs_rows: np.ndarray, mask_rows: np.ndarray, dec_rows: np.ndarray) -> torch.Tensor:
        """Run all members' brains; returns packed outputs [n, PACKED_WIDTH] on the CPU.
        On CUDA the copy back is asynchronous: synchronize before reading."""
        self._ensure_stage()
        n, EF, E = self.n, self._EF, L.kEntities
        s = self._stage_np
        s[:n, :EF] = obs_rows.reshape(n, EF)
        s[:n, EF:EF + E] = mask_rows
        s[:n, -1] = dec_rows
        s[n:] = 0.0
        s[n:, EF + L.kSelf] = 1.0
        if self.device.type != "cuda":
            self._stage.copy_(self._stage_host)
            return self._body()[:n]
        if self._graph is None:
            self._capture()  # before the real inputs go in (see _capture)
        self._stage.copy_(self._stage_host, non_blocking=True)
        self._graph.replay()
        self._out_host[:n].copy_(self._out[:n], non_blocking=True)
        return self._out_host[:n]
