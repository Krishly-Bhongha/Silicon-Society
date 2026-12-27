# Stage 1 experiment: plan and rules

Written 2026-12-27, before the experiment ran. After the first real run starts, the rules below do not change;
anything decided later is reported as exploratory. Settings: `configs/stage1.yaml`, `configs/stage1_study.yaml`.
Code: `silsoc/study.py` (runs and verdict), `silsoc/analysis/assay.py` (skill test).

## Question

Do small neural networks that pay for their own thinking get better at staying alive over generations, and does the
price of compute shape the brains that evolve?

## Design

- One world per run: 50 founders with untrained brains (hidden size 64 or 256, depth 0 or 2, equal numbers, shuffled
  over the power hosts), budding only (pairing cannot come back by mutation), Give as the only social action, conflict
  off, lifetime learning (PPO) on, 30,000 ticks.
- Two conditions, 8 seeds each. The same seed gives both conditions the same network.
  - **normal**: the default world.
  - **efficient**: hardware 8 times more efficient. The same energy buys 8 times the FLOPs, and the world supplies
    8 times the FLOPs. This is what "compute gets cheaper" means here.
- The first run (efficient, seed 0) follows the live laptop sensors. All other runs replay its trace, and one extra run
  repeats it exactly.
- A run is one observation. Agents in one world share ancestors and are not independent.

**Skill test (assay).** During a run, lifetimes also change with crowding and inherited wealth. So 48 random living
brains, saved every 10,000 ticks, are tested apart from their run: two networks they never saw (seeds 1000 and 1001),
founders' starting energy and share, no births, no learning, constant power, 6,000 ticks at most. Score: mean lifetime.
Compared in the same networks, at the same price per decision:

| Comparison | What it rules out |
| --- | --- |
| founders | no change since the start |
| random actions | no better than chance behaviour |
| drift: founders after as many mutations, without selection | change by accident, not by selection |
| forager: a scripted three-line rule | (reported only) how far evolved brains are from a simple good strategy |

## Rules for the verdict

Test: exact one-sided paired sign-flip test over runs, threshold p < 0.05.

1. **Speed.** 50,000 agent-steps/s in total. Reported as measured.
2. **Survival improves.** PASS only if, in BOTH conditions, brains from the end of the run outlive founders, random
   actions and drift (six tests, all must pass).
3. **Brains follow the price.** Averages over the last third of each run. PASS only if BOTH hidden size and depth are
   larger in the efficient world. With fewer than 6 seed pairs in which both worlds survive: undecided.
4. **Replay.** PASS if the repeated run ends in exactly the same state.

A run that dies out counts as "no improvement" in rule 2 and is left out, with its pair, of rule 3. All extinctions are
listed in the report.

## What we already know (pilots, seeds 100-103, not used in the experiment)

| Pilot | Runs | Result |
| --- | --- | --- |
| normal | 4 | all alive at tick 6,000 (90-249 agents). Hidden size 145-160 to 68-73, depth 0.9-1.0 to 0.2-0.8 |
| compute energy x 1/8, same FLOP supply | 2 | alive (271, 293); hidden size to 69-75: no different from normal |
| compute energy x 4 | 2 | one extinct; the other fell to 8 agents, then recovered to 122 |
| hardware x 8 efficient (3,000 ticks) | 2 | alive (252, 254); hidden size falls more slowly (147 against 86-107 at tick 500) but reaches 69-79 |

Skill at tick 5,000 (16 brains, one network; first 3,000 ticks of life): normal 1,927-2,323 against 1,185 for founders
and 1,270-1,424 for random; energy x 1/8: 2,400-2,414 against 1,743 and 1,594-1,653; energy x 4: 1,417 against 488
and 813. The forager reached the limit every time.

These pilots chose the conditions and the 6,000-tick limit (at 1,500 ticks up to half of the random agents were still alive).

**Expectation, stated in advance:** rule 1 fails (about 18,000 agent-steps/s measured with four normal worlds), rule 2
passes, rule 4 passes. Rule 3 probably fails: brains shrink towards the smallest size at every price tried, which
suggests that a larger brain earns nothing in a world this simple and steady.

## Limits

- 64 is the smallest hidden size, so the normal world has little room to go lower.
- Founders vary in brain size, so early shifts are sorting among founders, later ones also new mutations.
- The efficient world lets agents afford more learning, so a difference between conditions can come from learning too.
- Weights grow with relative mutation noise (about 5 times by tick 6,000); the report lists the growth of every run.
- One laptop and one power history: if the charger stays plugged in, power never varies.
