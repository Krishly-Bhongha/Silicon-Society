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


def _encode(P: dict[str, torch.Tensor], obs: torch.Tensor) -> torch.Tensor:
    """Per-entity MLP. obs [n, rows, F] -> embeddings [n, rows, d]."""
    e1 = torch.relu(torch.bmm(obs, P["enc_w1"]) + P["enc_b1"][:, None, :])
    return torch.bmm(e1, P["enc_w2"]) + P["enc_b2"][:, None, :]


def _think(spec: BrainSpec, P: dict[str, torch.Tensor], emb: torch.Tensor, emb_t: torch.Tensor,
           neg: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """(1 + depth) rounds of attention pooling queried by h, then a GRU step.

    h is [n, R, H]: R independent rows per agent that all use agent n's weights (R = 1
    for a decision; R = number of pieces in stored-state training). Weight matmuls are
    [R, k] x [k, m] per agent, so each agent's weights are read once per step whatever
    R is. emb [n*R, E, d], emb_t [n*R, d, E], neg [n*R, 1, E] are per row."""
    H = spec.hidden
    n, R = h.shape[:2]
    scale = 1.0 / math.sqrt(spec.embed)
    for _ in range(1 + spec.depth):
        q = torch.bmm(h, P["att_q"]).reshape(n * R, 1, -1)              # [n*R, 1, d]
        s = (torch.bmm(q, emb_t) * scale).masked_fill(neg, float("-inf"))
        a = torch.softmax(s, dim=-1)                                     # self row always unmasked
        ctx = torch.bmm(a, emb).reshape(n, R, -1)                        # [n, R, d]
        gi = torch.bmm(ctx, P["gru_wi"]) + P["gru_bi"][:, None, :]       # [n, R, 3H]
        gh = torch.bmm(h, P["gru_wh"]) + P["gru_bh"][:, None, :]
        r = torch.sigmoid(gi[..., :H] + gh[..., :H])
        z = torch.sigmoid(gi[..., H:2 * H] + gh[..., H:2 * H])
        cand = torch.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
        h = (1 - z) * cand + z * h
    return h


def _split_heads(out: torch.Tensor, tgt: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "verb": out[..., :N_VERBS],
        "item": out[..., N_VERBS:N_VERBS + N_ITEMS],
        "qty": out[..., N_VERBS + N_ITEMS:N_VERBS + N_ITEMS + N_QTY],
        "value": out[..., -1],
        "target": tgt,
    }


def forward(spec: BrainSpec, P: dict[str, torch.Tensor], obs: torch.Tensor, mask: torch.Tensor,
            h: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Batched forward over n agents, one decision each (inference).
    obs [n, E, F] float, mask [n, E] bool, h [n, H]; P[name] has a leading n axis.
    Returns (outputs, new h). Masked rows cannot influence anything: they are excluded
    from attention and from the target pointer."""
    scale = 1.0 / math.sqrt(spec.embed)
    emb = _encode(P, obs)                                                # [n, E, d]
    emb_t = emb.transpose(1, 2)                                          # [n, d, E]
    h = _think(spec, P, emb, emb_t, ~mask[:, None, :], h[:, None, :])[:, 0]
    out = torch.bmm(h[:, None, :], P["head_w"])[:, 0] + P["head_b"]
    tq = torch.bmm(h[:, None, :], P["tgt_q"])                            # [n, 1, d]
    tgt = (torch.bmm(tq, emb_t)[:, 0] * scale).masked_fill(~mask, float("-inf"))
    return _split_heads(out, tgt), h


def forward_sequence(spec: BrainSpec, P: dict[str, torch.Tensor], obs: torch.Tensor,
                     mask: torch.Tensor, h0: torch.Tensor, done: torch.Tensor | None = None
                     ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The same brain over a chunk of T decisions per agent (training, recurrent PPO).
    obs [n, T, E, F], mask [n, T, E] bool, done [n, T] (1 = the hidden state resets
    after that step). h0 is either [n, H] (one sequential pass) or [n, R, H]: the chunk
    is R consecutive pieces of T/R steps, piece r starting from stored state h0[:, r]
    (stored-state training). Outputs have shape [n, T, ...]; returns the final states.

    Identical maths to calling forward() step by step (tested). The encoder and heads,
    which do not depend on the recurrence, run once over all T steps; only attention +
    GRU loop over time, T/R steps with the R pieces as rows sharing each agent's
    weights (one weight read per step, not R)."""
    n, T, E, F = obs.shape
    d = spec.embed
    scale = 1.0 / math.sqrt(d)
    single = h0.dim() == 2
    h = h0[:, None, :] if single else h0                                 # [n, R, H]
    R = h.shape[1]
    pc = T // R
    emb_all = _encode(P, obs.reshape(n, T * E, F)).reshape(n, R, pc, E, d)
    mask_p = mask.reshape(n, R, pc, E)
    done_p = None if done is None else done.reshape(n, R, pc)
    hs = []
    for t in range(pc):
        if done_p is not None and t > 0:
            h = h * (1.0 - done_p[:, :, t - 1, None])
        emb = emb_all[:, :, t].reshape(n * R, E, d)
        neg = ~mask_p[:, :, t].reshape(n * R, 1, E)
        h = _think(spec, P, emb, emb.transpose(1, 2), neg, h)
        hs.append(h)
    h_all = torch.stack(hs, dim=2).reshape(n, T, -1)                     # [n, T, H] in time order
    h = h[:, 0] if single else h
    out = torch.bmm(h_all, P["head_w"]) + P["head_b"][:, None, :]        # [n, T, K]
    tq = torch.bmm(h_all, P["tgt_q"]).reshape(n * T, 1, d)
    keys = emb_all.reshape(n * T, E, d).transpose(1, 2)
    tgt = (torch.bmm(tq, keys).reshape(n, T, E) * scale).masked_fill(~mask, float("-inf"))
    return _split_heads(out, tgt), h


# ---- action sampling (factored heads with verb-conditional masks) --------------------

V = L.Verb
_USES_QTY = {int(V.Harvest.value), int(V.Give.value), int(V.Maintain.value), int(V.Reclaim.value),
             int(V.Reproduce.value), int(V.Take.value), int(V.Attack.value), int(V.Guard.value)}
_STRIKES = (int(V.Take.value), int(V.Attack.value))      # aimed at an agent row
_HOSTILE0 = int(V.Take.value)                            # hostile verbs are the last ones


def pair_mode_of(obs: torch.Tensor) -> torch.Tensor:
    """Each agent's (heritable) reproduction mode, read from its own self row."""
    return obs[..., L.kSelf, L.kSelfReproMode] > 0.5


def conflict_of(obs: torch.Tensor) -> torch.Tensor:
    """Whether the agent's world has hostile verbs (the condition), from its self row."""
    return obs[..., L.kSelf, L.kSelfConflict] > 0.5


def _verb_logp(logits: torch.Tensor, conflict: torch.Tensor | None):
    """(log-probs, entropy) over verbs. In a world without conflict the hostile verbs do
    not exist: probability 0, no gradient. None: no masking."""
    ok = torch.ones_like(logits, dtype=torch.bool)
    if conflict is not None:
        rows = torch.arange(logits.shape[1], device=logits.device)
        ok = (rows < _HOSTILE0)[None, :] | conflict[:, None]
    lp = torch.log_softmax(logits.masked_fill(~ok, float("-inf")), dim=1)
    finite = lp.masked_fill(~ok, 0.0)      # keeps 0 * -inf out of the gradient
    return lp, -(finite.exp() * ok * finite).sum(1)


def target_rows_for(verb: torch.Tensor, mask: torch.Tensor, pair: torch.Tensor | None = None) -> torch.Tensor:
    """Rows a verb may point at: Move -> neighbour hosts, Give -> co-located agents,
    Take, Attack -> co-located agents, Reproduce -> co-located agents only for
    pairing-mode agents (budding has no target)."""
    E = mask.shape[1]
    rows = torch.arange(E, device=mask.device)
    nbr = (rows >= L.kNbr0) & (rows < L.kNbr0 + L.kMaxNbr)
    agt = (rows >= L.kAgent0) & (rows < L.kAgent0 + L.kMaxAgents)
    is_move = (verb == int(V.Move.value))[:, None]
    is_give = (verb == int(V.Give.value))[:, None]
    for v in _STRIKES:
        is_give = is_give | (verb == v)[:, None]
    if pair is not None:
        is_give = is_give | ((verb == int(V.Reproduce.value)) & pair)[:, None]
    return mask & ((is_move & nbr) | (is_give & agt))


def _masked_logp(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    x = logits.masked_fill(~allowed, float("-inf"))
    has_any = allowed.any(dim=1, keepdim=True)
    x = torch.where(has_any, x, torch.zeros_like(x))  # no valid row: uniform dummy, logp unused
    return torch.log_softmax(x, dim=1)


def action_logp(o: dict[str, torch.Tensor], mask: torch.Tensor, acts: dict[str, torch.Tensor],
                pair: torch.Tensor | None = None, conflict: torch.Tensor | None = None):
    """Log-probability of given factored actions under the brain's outputs (torch, for
    PPO's re-evaluation in step 9). Only the parts an action uses contribute: target
    for Move/Give (when a valid row exists), item for Give, qty for verbs with an amount.
    Returns (log-prob, verb entropy)."""
    verb = acts["verb"]
    lp_verb, entropy = _verb_logp(o["verb"], conflict)
    allowed = target_rows_for(verb, mask, pair)
    lp_tgt = _masked_logp(o["target"], allowed)
    lp_item = torch.log_softmax(o["item"], dim=1)
    lp_qty = torch.log_softmax(o["qty"], dim=1)
    is_give = verb == int(V.Give.value)
    uses_qty = torch.zeros_like(is_give)
    for v in _USES_QTY:
        uses_qty |= verb == v
    zero = torch.zeros_like(lp_verb[:, 0])

    def pick(lp, a):
        # One-hot select instead of gather: gather's backward is a scatter-add, which is
        # not deterministic on CUDA. Unused (-inf) entries are zeroed before summing.
        onehot = torch.nn.functional.one_hot(a.long(), lp.shape[1]).bool()
        return torch.where(onehot, lp, torch.zeros_like(lp)).sum(1)

    logp = (pick(lp_verb, verb)
            + torch.where(allowed.any(dim=1), pick(lp_tgt, acts["target"]), zero)
            + torch.where(is_give, pick(lp_item, acts["item"]), zero)
            + torch.where(uses_qty, pick(lp_qty, acts["qty"]), zero))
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


def sample_actions_np(packed: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                      pair: np.ndarray | None = None, conflict: np.ndarray | None = None):
    """Sample factored actions on the CPU from packed logits [k, PACKED_WIDTH].
    Gumbel-max sampling: argmax(logits + Gumbel noise) draws exactly from softmax(logits).
    Returns (actions dict of int arrays, log-prob, verb entropy, value); log-probs
    follow the same rules as action_logp (tested to agree)."""
    x = packed.astype(np.float64)
    vl = x[:, PACKED["verb"]].copy()
    if conflict is not None:   # hostile verbs do not exist in a world without conflict
        vl[~conflict, _HOSTILE0:] = -np.inf
    lv = _np_log_softmax(vl)
    verb = _gumbel_argmax(lv, rng)

    is_move = (verb == int(V.Move.value))[:, None]
    is_give_col = ((verb == int(V.Give.value)) | np.isin(verb, _STRIKES))[:, None]
    if pair is not None:
        is_give_col = is_give_col | ((verb == int(V.Reproduce.value)) & pair)[:, None]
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
    entropy = -(np.exp(lv) * np.where(np.isfinite(lv), lv, 0.0)).sum(axis=1)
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
        shapes = _param_shapes(spec)
        self.P = {k: torch.zeros((capacity, *s), device=device) for k, s in shapes.items()}
        # Each agent's own Adam optimizer state (step 9): first and second moments per
        # parameter, a step count and a (heritable) learning rate per row. Adam is
        # elementwise, so stacked rows are exactly independent optimizers.
        self.adam_m = {k: torch.zeros((capacity, *s), device=device) for k, s in shapes.items()}
        self.adam_v = {k: torch.zeros((capacity, *s), device=device) for k, s in shapes.items()}
        self.adam_t = torch.zeros(capacity, device=device)
        self.lr = torch.zeros(capacity, device=device)
        self.h = torch.zeros((capacity, spec.hidden), device=device)

    @property
    def capacity(self) -> int:
        return self.h.shape[0]

    def _row_tensors(self) -> list[tuple[dict | None, str]]:
        """Every per-row tensor, as (container, key) so growth can replace it."""
        out = [(self.P, k) for k in self.P]
        out += [(self.adam_m, k) for k in self.adam_m] + [(self.adam_v, k) for k in self.adam_v]
        return out + [(None, "adam_t"), (None, "lr"), (None, "h")]

    def _get(self, c, k):
        return getattr(self, k) if c is None else c[k]

    def _set(self, c, k, v):
        if c is None:
            setattr(self, k, v)
        else:
            c[k] = v

    def _grow(self) -> None:
        self._graph = None  # new tensors: the recorded graph points at the old ones
        cap = self.capacity * 2
        for c, k in self._row_tensors():
            t = self._get(c, k)
            nt = torch.zeros((cap, *t.shape[1:]), device=self.device)
            nt[: self.n] = t[: self.n]
            self._set(c, k, nt)

    def add(self, agent: int, params: dict[str, torch.Tensor], h: torch.Tensor | None = None,
            learning_rate: float = 0.0) -> int:
        """New member with fresh optimizer state (children too: 4.8)."""
        if self.n == self.capacity:
            self._grow()
        row = self.n
        for k, t in params.items():
            self.P[k][row] = t.to(self.device)
            self.adam_m[k][row] = 0
            self.adam_v[k][row] = 0
        self.adam_t[row] = 0
        self.lr[row] = learning_rate
        self.h[row] = 0 if h is None else h.to(self.device)
        self.agents.append(agent)
        self.n += 1
        return row

    def remove(self, row: int) -> None:
        last = self.n - 1
        tensors = [self._get(c, k) for c, k in self._row_tensors()]
        if row != last:
            for t in tensors:
                t[row] = t[last]
            self.agents[row] = self.agents[last]
        for t in tensors:
            t[last] = 0
        self.agents.pop()
        self.n -= 1

    def rows_of(self, agents) -> list[int]:
        where = {a: i for i, a in enumerate(self.agents)}
        return [where[int(a)] for a in agents]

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
            self._out_host = torch.empty((cap, PACKED_WIDTH + self.spec.hidden), pin_memory=True)

    def _body(self) -> torch.Tensor:
        """Packed row = [action logits + value | hidden state after this tick]. The
        hidden state rides along so the learner can store it (stored-state training)
        without a separate device->host read."""
        cap, EF, E = self.capacity, self._EF, L.kEntities
        st = self._stage
        obs = st[:, :EF].view(cap, E, L.kFeatures)
        mask = st[:, EF:EF + E] > 0.5
        dec = st[:, -1] > 0.5
        o, h_new = forward(self.spec, self.P, obs, mask, self.h)
        self.h.copy_(torch.where(dec[:, None], h_new, self.h))  # only deciders update
        return torch.cat([pack_outputs(o), self.h], dim=1)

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
        """Run all members' brains; returns packed outputs [n, PACKED_WIDTH + H] on the CPU
        (columns PACKED_WIDTH: are the hidden state after this tick).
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
