#pragma once
// Agent body physics: per-tick energy drain (handoff 4.5) and wear.
//
//   D = (B_body + rho(T) * E_full) * (1 + a * w) + lambda * E_held + E_compute_used
//
// Pure functions of their inputs, so they can be tested against hand calculations.

namespace silsoc {

struct BodyParams {
    double store_max = 1000.0;     // max energy an agent can hold
    // Calibration (confirmed target: average idle agent starves in ~1000 ticks from full):
    //   starve time t = ln(1 + lambda*E0/c) / lambda with c = B_body + rho*E_full.
    //   t = 1000, lambda = 0.001, E0 = 1000  =>  c = 1/(e-1) ~= 0.582.
    //   Average agent (share 1/50): E_full = 2.8, rho_cool = 0.10 -> 0.28; so B_body ~= 0.30.
    double body_drain = 0.30;      // B_body
    double rho_cool = 0.10;        // idle fraction of E_full at or below t_cool
    double rho_hot = 0.20;         // idle fraction at or above t_hot
    double t_cool = 25.0;
    double t_hot = 85.0;
    double wear_a = 1.0;           // a: idle cost doubles at w = 1 (proposed)
    double self_discharge = 0.001; // lambda: carried-energy leak per tick (half-life ~693)
    // Wear. w = w_rev + w_irr. Irreversible part reaches 1 after ~20,000 ticks (confirmed).
    double irr_wear_rate = 1.0 / 20000.0;   // per tick of age
    double rev_wear_rate = 1.0 / 20000.0;   // per tick of age, removable by maintenance (step 7)
    // Extra reversible wear from computing hot: per degree above t_cool, at full compute use.
    // At t_hot with full use this adds one more rev_wear_rate per tick.
    double heat_wear_coef = (1.0 / 20000.0) / 60.0;
    // Maintenance (proposed): spending energy removes reversible wear. Offsetting the
    // base reversible wear rate (5e-5/tick) costs 0.05 energy/tick, ~9% of idle drain.
    double maintain_efficiency = 1.0e-3;  // reversible wear removed per energy unit
    double maintain_max = 10.0;           // energy one Maintain action spends at qty 1.0
};

struct ComputeParams {
    // B: world FLOPs per tick. Calibrated in step 9 so that an average agent (share
    // 1/50) with the default brain (GRU-128, depth 0) can just afford to decide every
    // tick AND pay one PPO update per 128-decision chunk with its whole allocation
    // (0.39 + 573/128 = 4.87 MFLOPs/tick). Bigger brains learn less often.
    double budget_flops = 2.5e8;
    // Energy units per FLOP, scaled with B so an average agent's E_full stays
    // 0.02 * 2.5e8 * 5.6e-7 = 2.8 (the step-4 energy calibration is unchanged).
    double energy_per_flop = 5.6e-7;

    // Compute cycle (4.3). Values proposed, not confirmed.
    // Wear converts owned share into salvage at the agent's host: per tick an agent
    // loses share * wear_share_loss * w. At w = 1 that is a half-life of ~7,000 ticks.
    double wear_share_loss = 1.0e-4;
    // Reclaiming salvage: at most this much share per agent per tick (an average dead
    // agent's 0.02 share takes one agent 20 ticks; 1e-4 until step 10a finding 3), and energy per unit share reclaimed.
    double reclaim_rate = 1.0e-3;
    double reclaim_energy_per_share = 2000.0;  // 0.02 share costs 40 energy (~70 idle ticks)
};

// rho(T): linear between (t_cool, rho_cool) and (t_hot, rho_hot), flat outside.
double idle_fraction(const BodyParams& p, double temperature);

struct Drain {
    double idle = 0;     // (B_body + rho*E_full) * (1 + a*w)
    double leak = 0;     // lambda * E_held
    double compute = 0;  // E_compute_used
    double total() const { return idle + leak + compute; }
};

Drain compute_drain(const BodyParams& p, double temperature, double e_full, double wear,
                    double e_held, double e_compute_used);

// Reversible wear added this tick. compute_fraction in [0,1] = flops used / allocation.
double reversible_wear_increment(const BodyParams& p, double temperature, double compute_fraction);

}  // namespace silsoc
