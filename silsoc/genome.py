"""The heritable part of an agent: what passes to children (gene's-eye view).

Agents are temporary carriers; what the experiment tracks is which genomes and
weights persist (DESIGN_STATUS, Krish 2026-12-22). Step 9 defines the genome's
contents; step 10 adds inheritance with mutation.

Reward is part of the genome (Krish, 2026-12-22): reward = w . signals, where the
signals are things an agent senses about its OWN body. Generation 0 starts at
alive = 1, child = 1000 (= r / (1 - gamma), relatedness ~1, gamma 0.999); the other
weights start at 0 and only matter if evolution moves them. Deliberately absent:
compute share, gifts, kin nearby, age (wealth or social judgements, Rejected list).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from silsoc.brains.flops import BrainSpec

REWARD_SIGNALS = ("alive", "child", "energy", "wear", "heat", "damage")
N_SIGNALS = len(REWARD_SIGNALS)
GAMMA = 0.999
GEN0_REWARD = np.array([1.0, 1.0 / (1.0 - GAMMA), 0.0, 0.0, 0.0, 0.0])
GEN0_LEARNING_RATE = 3e-4


def gen0_reward() -> np.ndarray:
    return GEN0_REWARD.copy()


# Weight noise per birth, relative to each tensor's RMS. 0.01 and 0.03 gave selection nothing
# to act on; 0.3 beat 0.1 over 5,000 ticks (DESIGN_STATUS, step 10a finding 5), but over 30,000
# ticks it evolves down to 0.12-0.15. 0.15 itself has not been compared yet.
GEN0_MUTATION_SCALE = 0.15
KIN_DIMS = 4   # length of the visible kin tag (obs_layout.kKinDims)


@dataclass
class Genome:
    spec: BrainSpec = field(default_factory=BrainSpec)
    reward_w: np.ndarray = field(default_factory=gen0_reward)   # [N_SIGNALS]
    learning_rate: float = GEN0_LEARNING_RATE                   # heritable (5.1)
    mutation_scale: float = GEN0_MUTATION_SCALE                 # heritable (5.1)
    repro_mode: int = 0                                         # 0 budding, 1 pairing (4.8)
    # Visible marker, inherited with the WEIGHTS (from the same parent) and slowly mutating, so
    # agents carrying related weights look alike. Nothing in the world acts on it; brains
    # may. None: a founder, which gets a random tag from the pool.
    kin_tag: np.ndarray | None = None
    # Lineage (gene's-eye bookkeeping, not heritable traits): set by the pool.
    genome_id: int = -1
    parents: tuple = ()          # genome ids of the parent(s); () for founders
    founder: int = -1            # genome id of the generation-0 ancestor (weights' line)
    generation: int = 0

    def __post_init__(self) -> None:
        self.reward_w = np.asarray(self.reward_w, dtype=np.float64)
        if self.reward_w.shape != (N_SIGNALS,):
            raise ValueError(f"reward_w must have {N_SIGNALS} weights {REWARD_SIGNALS}")
        if self.kin_tag is not None:
            self.kin_tag = np.asarray(self.kin_tag, dtype=np.float32)
            if self.kin_tag.shape != (KIN_DIMS,):
                raise ValueError(f"kin_tag must have {KIN_DIMS} values")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate must be positive")
        if not self.mutation_scale >= 0:
            raise ValueError("mutation_scale must be >= 0")
        if self.repro_mode not in (0, 1):
            raise ValueError("repro_mode must be 0 (budding) or 1 (pairing)")
