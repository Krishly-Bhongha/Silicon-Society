#pragma once
// The physical world: hosts (sites) on the network graph with energy and heat,
// and agents' bodies living on those hosts.
//
// Tick order (one world tick):
//   0. think()       - each agent spends its allocation on its pending decision
//                      (slow thinking, 4.2); agents that finish get decided = 1
//   1. agent phase   - brains run for decided agents; actions apply: agent_harvest,
//                      start_move, request_reclaim; use_compute for other work (learning)
//   2. physics phase - tick(): reclaims resolved, agent drain + wear + death,
//                      migrations advance, energy inflow, heat shedding, ledger close
//
// Genesis: spawn_agent() is allowed only before the first think()/tick(). At that
// moment the share supply closes: any share not handed out becomes salvage spread
// evenly over all hosts, and from then on owned + salvage == 1 exactly (4.2, 4.3).
//
// Energy bookkeeping (all checked by tests):
//   hosts:   d(host stock)  = inflow - spilled - harvested
//   agents:  d(agent store) = harvested + endowed - drained
//   heat:    d(heat)        = heat_added - heat_shed          (drained energy becomes heat)
//   world:   d(hosts + agents + heat) = inflow + endowed - spilled - heat_shed
// Compute shares: sum(agent shares) + sum(host salvage) == issued shares, always.
#include <cstdint>
#include <vector>

#include "silsoc/graph.hpp"
#include "silsoc/physiology.hpp"

namespace silsoc {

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
    // One world per run with a population that grows through reproduction: carrying
    // capacity is ~50 at default inflow, so 1024 leaves ~20x headroom. Raise it together
    // with inflow_total and budget_flops for bigger societies.
    int max_agents = 1024;
    BodyParams body;
    ComputeParams compute;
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
    std::int64_t deaths = 0;
    std::int64_t births = 0;
    std::int64_t decisions = 0;   // decisions completed
};

class World {
public:
    explicit World(const WorldParams& p);

    // ---- population ----
    // Create an agent at `site` with energy taken from outside the world (ledger: endowed)
    // and a compute share. Only for initial population; reproduction (step 10) will
    // transfer energy and share from parents instead. Returns the slot, or -1 if full.
    int spawn_agent(int site, double energy, double share);

    // ---- agent-phase actions (return what actually happened) ----
    // Move up to `amount` from the agent's host into its store (bounded by store space).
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

private:
    bool valid_agent(int a) const;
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
    EnergyLedger cur_, last_, total_;
};

}  // namespace silsoc
