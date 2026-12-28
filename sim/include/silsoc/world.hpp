#pragma once
// The physical world: hosts (sites) on the network graph with energy and heat,
// and agents' bodies living on those hosts.
//
// Tick order (one world tick):
//   0. think()         - each agent spends its allocation on its pending decision
//                        (slow thinking, 4.2). An agent whose decision BEGINS this tick
//                        gets a fresh observation row (a snapshot it will act on);
//                        agents that finish get decided = 1.
//   1. agent phase     - brains read obs rows of decided agents and write the action
//                        buffers; apply_actions() applies them all in one call.
//                        Spare allocation can go to other work via use_compute (learning).
//   2. physics phase   - tick(): harvest, gift and reclaim requests resolved
//                        simultaneously (no slot-order advantage), agent drain + wear +
//                        death, migrations advance, energy inflow, heat shedding.
//
// Genesis: spawn_agent() is allowed only before the first think()/tick(). At that
// moment the share supply closes: any share not handed out becomes salvage spread
// evenly over all hosts, and from then on owned + salvage == 1 exactly (4.2, 4.3).
//
// Energy bookkeeping (all checked by tests):
//   hosts:   d(host stock)  = inflow - spilled - harvested
//   agents:  d(agent store) = harvested + endowed - drained   (gifts move energy between
//            agents and cancel out; maintenance and reclaim energy are part of drained)
//   heat:    d(heat)        = heat_added - heat_shed          (drained energy becomes heat)
//   world:   d(hosts + agents + heat) = inflow + endowed - spilled - heat_shed
// Compute shares: sum(agent shares) + sum(host salvage) == issued shares, always.
#include <cstdint>
#include <vector>

#include "silsoc/graph.hpp"
#include "silsoc/obs_layout.hpp"
#include "silsoc/physiology.hpp"
#include "silsoc/tally.hpp"
#include "silsoc/rng.hpp"

namespace silsoc {

// Conflict (step 10b, values proposed). Off by default: the comparison condition.
// Every hostile act is decided by compute. An attacker commits p FLOPs of this tick's
// spare allocation; against a victim whose guard holds g FLOPs it succeeds to the degree
//   s = p / (p + g + toughness)          (deterministic, no dice)
// Both sides pay for their compute (energy, which becomes heat) whatever the outcome.
struct ConflictParams {
    bool enabled = false;
    double toughness = 1.0e6;   // FLOPs: resistance of an unguarded body (~1/5 of an average
                                // agent's allocation per tick)
    double take_max = 100.0;    // energy one Take moves at s = 1
    double attack_wear = 0.1;   // reversible wear one Attack adds at s = 1 (repair: 100 energy)
    int guard_ticks = 10;       // a guard is paid once and holds this many ticks
};

struct WorldParams {
    GraphParams graph;
    int n_power_sites = 12;
    // Carrying capacity (confirmed: inflow ~1.5-2x total drain of 50 average agents).
    // Average agent drain ~2.5/tick at half compute use (0.58 idle + 1.4 compute + ~0.5 leak),
    // ~3.9 at full use; 50 agents => 125..195. 250 = 2x at half use, 1.3x at full use.
    double inflow_total = 250.0;         // energy units/tick entering the world at inflow_scale 1
    double power_capacity_ticks = 20.0;  // a power host stores at most this many ticks of its inflow
    // Heat is the only crowding cost (4.6), so it must bite. Equilibrium rise at a host is
    // input / (shed_rate * heat_capacity). Proposed target: ~10 agents computing flat out
    // (~3.9/tick each, ~39 total) at one host reach t_hot (+60 deg): 39 / (0.05 * 60) ~= 13.
    double heat_capacity = 13.0;         // heat units per degree above ambient
    double shed_rate = 0.05;             // fraction of heat shed per tick at shed_scale 1
    double ambient = 25.0;               // ambient temperature (degrees)
    // Fixed slot capacity (buffers never reallocate, so zero-copy views stay valid).
    // This IS the population cap (Krish, 2026-12-22): when every slot is taken, a birth
    // fails (spawn returns -1); nobody is killed to make room. Energy, not the cap,
    // should normally limit population (carrying capacity ~50-150 at default inflow).
    // A separate 5 GB brain-memory budget (silsoc.brains.flops) also gates births.
    int max_agents = 500;
    BodyParams body;
    ComputeParams compute;
    // Reproduction (step 10, proposed): building a child's body costs energy (becomes heat
    // at the host), split between the parents; a mating offer stays open this many ticks.
    double birth_cost = 50.0;
    // Minimum viable child (step 10a, finding 3): a birth fails, at no cost, unless the
    // child would get at least this much energy and enough share to run this many
    // decisions per tick. The parents' decision cost stands in for the child's (its brain
    // may still mutate); for a pair, the larger one. A process that cannot run never starts.
    double min_child_energy = 100.0;
    double min_child_think = 1.0;
    int offer_ticks = 10;
    ConflictParams conflict;
};

// Per-tick inputs from outside the simulation (live sensors or a replayed trace, step 6).
// Nothing in here may depend on the simulation's own power draw (safeguard 2).
struct Environment {
    double inflow_scale = 1.0;  // 1 = charger plugged in; lower on battery / power saving
    double shed_scale = 1.0;    // < 1 when the real laptop is hot: hosts shed heat slower
};

// Host state, structure-of-arrays: column i is host i.
struct Sites {
    std::vector<double> energy;        // harvestable energy stock
    std::vector<double> energy_cap;    // max stock (0 for non-power hosts)
    std::vector<double> inflow_share;  // fraction of world inflow (0 for non-power hosts)
    std::vector<double> heat;          // heat above ambient, in heat units
    std::vector<double> salvage;       // unowned compute share lying at this host (4.3)
    std::vector<std::uint8_t> is_power;
};

// Agent bodies, structure-of-arrays over fixed slots [0, max_agents).
struct Agents {
    std::vector<std::uint8_t> alive;
    std::vector<std::uint64_t> id;      // stable identity code (never reused)
    std::vector<double> energy;         // energy store
    std::vector<double> share;          // fraction of B owned (permanent share, 4.2)
    std::vector<double> wear_rev;       // reversible wear (maintenance can remove it, step 7)
    std::vector<double> wear_irr;       // irreversible wear (grows with age)
    std::vector<std::int64_t> age;      // ticks lived
    std::vector<std::int32_t> site;     // current host; while migrating, the origin host
    std::vector<std::int32_t> dest;     // migration destination, -1 if not migrating
    std::vector<std::int32_t> transit_left;  // ticks of migration remaining
    std::vector<double> flops_used;     // FLOPs used in the current tick
    std::vector<double> last_drain;     // energy drained last tick (observable by the agent)
    // Slow thinking (4.2): FLOPs one decision costs (from the brain), progress toward the
    // current decision, and whether a decision completed in this tick's think().
    std::vector<double> decision_cost;
    std::vector<double> progress;
    std::vector<std::uint8_t> decided;
    std::vector<double> reclaim_request;  // share requested this tick (resolved in tick())
    std::vector<double> harvest_request;  // energy requested this tick (resolved in tick())
    std::vector<double> recv_energy;      // energy received by gifts in the last tick
    std::vector<double> recv_share;       // share received by gifts in the last tick
    // Reproduction (step 10). repro_mode is a heritable trait set from the genome.
    std::vector<std::uint8_t> repro_mode;    // 0 budding, 1 pairing
    std::vector<std::uint64_t> offer_to;     // id of the agent I offered to mate with (0: none)
    std::vector<std::int64_t> offer_expiry;  // last tick the offer is open
    std::vector<double> offer_frac;          // fraction I committed when offering
    std::vector<std::uint64_t> parent_a;     // ids of the parents (0: founder / none)
    std::vector<std::uint64_t> parent_b;
    // Memory a child of this agent would need (bytes; set by the brain pool from the
    // genome, conservatively one brain size up). Births draw it from memory_free.
    std::vector<double> child_mem;
    // Conflict (step 10b).
    std::vector<double> guard_flops;        // strength of the current guard
    std::vector<std::int64_t> guard_until;  // last tick it holds (-1: none)
    std::vector<double> recv_damage;        // wear damage received in the last tick
    std::vector<double> stolen;             // energy taken from me in the last tick
    // Visible heritable marker, [max_agents][kKinDims]. No rule of the world reads it:
    // whether to treat look-alikes differently is up to the brains.
    std::vector<float> kin_tag;
};

// One resolved transfer between two agents (kept for one tick so the receiver's
// next observation can show who gave what).
struct Gift {
    int from = -1;
    int to = -1;
    double energy = 0;
    double share = 0;
};

// A Take or Attack: queued with the compute committed, resolved in tick(), then kept one
// tick so the victim can see who did it.
struct Strike {
    int from = -1;
    int to = -1;
    bool attack = false;   // false: Take
    double flops = 0;      // compute committed
    double energy = 0;     // energy taken
    double damage = 0;     // wear added
};

// A birth request (queued by apply_actions, resolved in tick()) and a resolved birth.
struct BirthRequest {
    int a = -1, b = -1;         // parents (b = -1 for budding)
    double frac_a = 0, frac_b = 0;
};
struct Birth {
    int child = -1, parent_a = -1, parent_b = -1;
    double energy = 0, share = 0;
};

// Every unit of energy that enters, moves or leaves, for one tick.
struct EnergyLedger {
    double inflow = 0;     // entered the world at power hosts
    double spilled = 0;    // arrived at a full power host and was lost
    double harvested = 0;  // moved from host stocks into agent stores
    double endowed = 0;    // given to agents at spawn from outside the world (initial population)
    double drained = 0;    // paid by agents (becomes heat at their host)
    double heat_added = 0; // waste heat deposited
    double heat_shed = 0;  // heat radiated out of the world
    double flops = 0;      // FLOPs used by all agents
    double reclaim_energy = 0;    // energy paid to reclaim salvage (part of `drained`)
    double share_to_salvage = 0;  // share turned into salvage (death + wear)
    double share_reclaimed = 0;   // salvage turned back into owned share
    double given_energy = 0;      // energy moved between agents by Give
    double given_share = 0;       // share moved between agents by Give
    double maintain_energy = 0;   // energy spent on maintenance (part of `drained`)
    double birth_cost = 0;        // energy spent building children's bodies (part of `drained`)
    double born_energy = 0;       // energy moved from parents to children
    double born_share = 0;        // share moved from parents to children
    double taken_energy = 0;      // energy moved between agents by Take
    double damage = 0;            // wear added by Attack
    double conflict_flops = 0;    // compute committed to Take, Attack and Guard (part of `flops`)
    std::int64_t takes = 0;       // strikes that landed on a present victim
    std::int64_t attacks = 0;
    std::int64_t guards = 0;
    std::int64_t escaped = 0;     // strikes whose victim was leaving or gone
    std::int64_t deaths = 0;
    std::int64_t births = 0;
    std::int64_t decisions = 0;   // decisions completed
    std::int64_t actions = 0;     // non-noop actions applied
    std::int64_t invalid_actions = 0;  // actions that could not apply (bad/stale target, ...)
    std::int64_t failed_births = 0;    // birth requests that could not be met (no slot, energy, ...)
};

class World {
public:
    explicit World(const WorldParams& p);

    // ---- population ----
    // Create an agent at `site` with energy taken from outside the world (ledger: endowed)
    // and a compute share. Only for initial population; reproduction (step 10) will
    // transfer energy and share from parents instead. Returns the slot, or -1 if full.
    int spawn_agent(int site, double energy, double share);

    // ---- batched actions (the normal path: one call per tick) ----
    // Applies the action buffers for every agent with decided == 1; other agents'
    // entries are ignored (a thinking agent does nothing). Resets the buffers to Noop.
    // Must be called after think() and before tick().
    void apply_actions();

    // ---- single-agent operations (tests, and used by apply_actions) ----
    // Request up to `amount` from the agent's host (bounded by store space). Resolved
    // simultaneously in tick(): contested stocks are split in proportion to requests.
    // Returns the amount requested.
    double agent_harvest(int agent, double amount);
    // Begin migrating to an adjacent host. False if not adjacent, migrating or dead.
    bool start_move(int agent, int to_site);
    // Use FLOPs this tick, bounded by the allocation share*B. Returns FLOPs granted.
    double use_compute(int agent, double flops);
    // Ask for up to `share` of the salvage at the agent's host (capped by reclaim_rate).
    // Resolved simultaneously in tick(): competing requests at a host get proportional
    // fractions, and energy is paid only for what was received.
    double request_reclaim(int agent, double share);
    // FLOPs one decision of this agent's brain costs (set by the brain, step 8).
    void set_decision_cost(int agent, double flops);
    // Heritable reproduction mode (0 budding, 1 pairing), set from the genome.
    void set_repro_mode(int agent, int mode);
    // Visible kin tag (kKinDims values), set from the genome.
    void set_kin_tag(int agent, const float* tag);
    // Memory accounting for births (set by the brain pool): bytes a child of this agent
    // would need, and bytes still free in the world's memory budget. Each birth draws
    // its child_mem from memory_free; a birth that would not fit fails.
    void set_child_mem(int agent, double bytes);
    void set_memory_free(double bytes) { memory_free_ = bytes; }
    double memory_free() const { return memory_free_; }
    // Births resolved in the last tick (children's slots and their parents).
    const std::vector<Birth>& births_last() const { return births_last_; }

    // ---- think phase ----
    void think();

    // ---- host-level operations (also used by the tests) ----
    double harvest(int site, double amount);  // take from a host stock (no agent)
    void add_heat(int site, double heat);

    // ---- physics phase ----
    void tick(const Environment& env);

    // ---- queries ----
    const Graph& graph() const { return graph_; }
    const Sites& sites() const { return sites_; }
    const Agents& agents() const { return agents_; }
    const WorldParams& params() const { return params_; }
    std::int64_t tick_count() const { return tick_; }
    int n_alive() const;
    double temperature(int site) const;
    double allocation_flops(int agent) const;   // share * B
    double e_full(int agent) const;             // energy to run the allocation flat out
    double total_shares() const;                // owned + salvage (+ unissued before genesis)
    bool genesis_done() const { return genesis_done_; }
    const EnergyLedger& last_ledger() const { return last_; }
    const EnergyLedger& total_ledger() const { return total_; }
    std::uint64_t state_hash() const;

    // ---- checkpoints (step 11) ----
    // Everything that can influence the future or is visible outside, as bytes. Load into
    // a World built from the SAME WorldParams; it then continues bit-identically. Throws
    // (before changing anything) on a damaged state or one from another graph or layout.
    std::vector<std::uint8_t> save_state() const;
    void load_state(const std::uint8_t* data, std::size_t size);
    // Resolved in the last tick: who took from, hurt or gave to whom.
    const std::vector<Strike>& strikes_last() const { return strikes_last_; }
    const std::vector<Gift>& gifts_last() const { return gifts_last_; }

    // ---- measurements (tally.hpp): read by the logs, never by the world ----
    struct StrikeDetail { double flops = 0, guard = 0; };  // compute on both sides
    struct Measures {
        std::vector<double> life;            // [max_agents][tally::kColumns], since birth
        std::vector<double> recent;          // [max_agents][tally::kFlows], fading sums
        std::vector<std::int64_t> decision;  // [max_agents][decision::kColumns]
        std::vector<double> total;           // [tally::kColumns], all agents that ever lived
        std::vector<std::int64_t> birth_fails;  // [birth_fail::kReasons]
        // Within the current tick only:
        std::vector<double> flow, thinking, fighting;
    };
    const Measures& measures() const { return measures_; }
    const std::vector<StrikeDetail>& strike_details_last() const { return strike_details_last_; }
    // Saved next to the world state, so a resumed run continues its records.
    std::vector<std::uint8_t> save_measures() const;
    void load_measures(const std::uint8_t* data, std::size_t size);

    // ---- observation and action buffers (zero-copy views in Python) ----
    std::vector<float>& obs() { return obs_; }                  // [max_agents][E][F]
    std::vector<std::uint8_t>& obs_mask() { return obs_mask_; } // [max_agents][E]
    std::vector<std::uint64_t>& obs_ids() { return obs_ids_; }  // [max_agents][E] agent ids
    std::vector<std::int32_t>& act_verb() { return act_verb_; }
    std::vector<std::int32_t>& act_target() { return act_target_; }
    std::vector<std::int32_t>& act_qty() { return act_qty_; }
    std::vector<std::int32_t>& act_item() { return act_item_; }

private:
    // The ONE list of world state. Hashing, saving and loading all walk it, so they cannot
    // disagree. A new state field must be added here (and only here).
    template <class Ar>
    void visit_state(Ar& ar);
    std::vector<std::uint64_t> state_header() const;
    bool valid_agent(int a) const;
    void observe(int agent, const std::vector<std::vector<int>>& at_site);
    void clear_observation(int agent);
    void apply_one(int agent);
    bool do_give(int agent, int target_row, int item, double frac);
    void maintain(int agent, double frac);
    bool do_reproduce(int agent, int target_row, double frac);
    void resolve_births();
    bool do_strike(int agent, int target_row, bool attack, double frac);
    bool do_guard(int agent, double frac);
    bool guarding(int agent) const { return agents_.guard_until[agent] >= tick_; }
    void resolve_strikes();
    int free_slot() const;
    void book(int agent, tally::Column c, double x) {
        measures_.life[static_cast<std::size_t>(agent) * tally::kColumns + c] += x;
        measures_.total[c] += x;
        if (c < tally::kFlows) measures_.flow[static_cast<std::size_t>(agent) * tally::kFlows + c] += x;
    }
    void birth_failed(const BirthRequest& r, birth_fail::Reason why);
    template <class Ar>
    void visit_measures(Ar& ar);
    void init_slot(int slot, int site, double energy, double share);
    void resolve_harvests();
    void resolve_gifts();
    void apply_inflow(const Environment& env);
    void shed_heat(const Environment& env);
    void agents_physics();
    void resolve_reclaims();
    void close_genesis();
    void kill(int agent);

    WorldParams params_;
    Graph graph_;
    Sites sites_;
    Agents agents_;
    std::int64_t tick_ = 0;
    std::uint64_t next_id_ = 1;
    bool genesis_done_ = false;
    bool thought_this_tick_ = false;
    bool acted_this_tick_ = false;
    Rng rng_actions_;  // subsampling co-located agents when more than 8 share a host

    // Observation buffers + what each row referred to when it was written, so a
    // decision made on a snapshot is applied to the same host/agent (or fails).
    std::vector<float> obs_;
    std::vector<std::uint8_t> obs_mask_;
    std::vector<std::uint64_t> obs_ids_;
    std::vector<std::int32_t> obs_nbr_host_;    // [max_agents][kMaxNbr]
    std::vector<std::int32_t> obs_agent_slot_;  // [max_agents][kMaxAgents]
    std::vector<std::int32_t> act_verb_, act_target_, act_qty_, act_item_;
    std::vector<Gift> gifts_pending_;  // queued this tick, resolved in tick()
    std::vector<Gift> gifts_last_;     // resolved last tick (visible in observations)
    std::vector<Strike> strikes_pending_, strikes_last_;
    std::vector<BirthRequest> births_pending_;
    double memory_free_ = 1e300;  // unlimited until a brain pool sets it
    std::vector<Birth> births_last_;
    EnergyLedger cur_, last_, total_;
    Measures measures_;
    std::vector<StrikeDetail> strike_details_last_;
};

}  // namespace silsoc
