#include "silsoc/world.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "silsoc/hash.hpp"
#include "silsoc/rng.hpp"

namespace silsoc {

World::World(const WorldParams& p) : params_(p), graph_(generate_graph(p.graph)) {
    const int n = graph_.n_sites();
    if (p.n_power_sites < 1 || p.n_power_sites > n) {
        throw std::invalid_argument("n_power_sites must be in [1, n_sites]");
    }
    if (p.max_agents < 1) throw std::invalid_argument("max_agents must be >= 1");

    sites_.energy.assign(n, 0.0);
    sites_.energy_cap.assign(n, 0.0);
    sites_.inflow_share.assign(n, 0.0);
    sites_.heat.assign(n, 0.0);
    sites_.salvage.assign(n, 0.0);
    sites_.is_power.assign(n, 0);

    const auto m = static_cast<std::size_t>(p.max_agents);
    agents_.alive.assign(m, 0);
    agents_.id.assign(m, 0);
    agents_.energy.assign(m, 0.0);
    agents_.share.assign(m, 0.0);
    agents_.wear_rev.assign(m, 0.0);
    agents_.wear_irr.assign(m, 0.0);
    agents_.age.assign(m, 0);
    agents_.site.assign(m, -1);
    agents_.dest.assign(m, -1);
    agents_.transit_left.assign(m, 0);
    agents_.flops_used.assign(m, 0.0);
    agents_.last_drain.assign(m, 0.0);

    Rng rng(p.graph.seed, Stream::Sites);

    // Choose power hosts: partial Fisher-Yates shuffle, deterministic given the seed.
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < p.n_power_sites; ++i) {
        const int j = i + static_cast<int>(rng.below(static_cast<std::uint64_t>(n - i)));
        std::swap(order[i], order[j]);
    }

    // Unequal inflow shares (uniform weights in [0.5, 1.5), normalised): some power
    // hosts are richer than others, which gives agents something to compete over.
    double wsum = 0;
    std::vector<double> w(p.n_power_sites);
    for (double& x : w) wsum += (x = rng.uniform(0.5, 1.5));
    for (int i = 0; i < p.n_power_sites; ++i) {
        const int s = order[i];
        sites_.is_power[s] = 1;
        sites_.inflow_share[s] = w[i] / wsum;
        sites_.energy_cap[s] = p.power_capacity_ticks * p.inflow_total * sites_.inflow_share[s];
        sites_.energy[s] = sites_.energy_cap[s];  // the world starts full (generous early world, 4.7)
    }
}

// ---------------------------------------------------------------------------
// population

bool World::valid_agent(int a) const {
    return a >= 0 && a < params_.max_agents && agents_.alive[a];
}

int World::spawn_agent(int site, double energy, double share) {
    if (site < 0 || site >= graph_.n_sites()) throw std::out_of_range("spawn_agent: bad site");
    if (energy < 0 || energy > params_.body.store_max) {
        throw std::invalid_argument("spawn_agent: energy must be in [0, store_max]");
    }
    if (share < 0 || total_shares() + share > 1.0 + 1e-12) {
        throw std::invalid_argument("spawn_agent: total shares would exceed 1");
    }
    int slot = -1;
    for (int a = 0; a < params_.max_agents; ++a) {
        if (!agents_.alive[a]) {
            slot = a;
            break;
        }
    }
    if (slot < 0) return -1;

    agents_.alive[slot] = 1;
    agents_.id[slot] = next_id_++;
    agents_.energy[slot] = energy;
    agents_.share[slot] = share;
    agents_.wear_rev[slot] = 0;
    agents_.wear_irr[slot] = 0;
    agents_.age[slot] = 0;
    agents_.site[slot] = site;
    agents_.dest[slot] = -1;
    agents_.transit_left[slot] = 0;
    agents_.flops_used[slot] = 0;
    agents_.last_drain[slot] = 0;
    cur_.endowed += energy;
    return slot;
}

void World::kill(int a) {
    // Death (4.3): the agent's whole share becomes unowned salvage at its host.
    sites_.salvage[agents_.site[a]] += agents_.share[a];
    agents_.share[a] = 0;
    agents_.energy[a] = 0;
    agents_.alive[a] = 0;
    agents_.dest[a] = -1;
    agents_.transit_left[a] = 0;
    agents_.flops_used[a] = 0;
    ++cur_.deaths;
}

// ---------------------------------------------------------------------------
// agent-phase actions

double World::agent_harvest(int a, double amount) {
    if (!valid_agent(a) || agents_.dest[a] >= 0) return 0.0;  // migrating agents cannot work
    const double space = std::max(0.0, params_.body.store_max - agents_.energy[a]);
    const double taken = harvest(agents_.site[a], std::min(amount, space));
    agents_.energy[a] += taken;
    return taken;
}

bool World::start_move(int a, int to) {
    if (!valid_agent(a) || agents_.dest[a] >= 0) return false;
    const int from = agents_.site[a];
    for (int k = graph_.offsets[from]; k < graph_.offsets[from + 1]; ++k) {
        if (graph_.nbr[k] == to) {
            agents_.dest[a] = to;
            agents_.transit_left[a] = graph_.travel_ticks[graph_.nbr_edge[k]];
            return true;
        }
    }
    return false;
}

double World::use_compute(int a, double flops) {
    if (!valid_agent(a) || agents_.dest[a] >= 0 || flops <= 0) return 0.0;
    const double room = std::max(0.0, allocation_flops(a) - agents_.flops_used[a]);
    const double granted = std::min(flops, room);
    agents_.flops_used[a] += granted;
    return granted;
}

// ---------------------------------------------------------------------------
// host-level operations

double World::harvest(int site, double amount) {
    if (amount <= 0) return 0.0;
    const double taken = std::min(amount, sites_.energy[site]);
    sites_.energy[site] -= taken;
    cur_.harvested += taken;
    return taken;
}

void World::add_heat(int site, double heat) {
    if (heat <= 0) return;
    sites_.heat[site] += heat;
    cur_.heat_added += heat;
}

// ---------------------------------------------------------------------------
// queries

int World::n_alive() const {
    return static_cast<int>(std::count(agents_.alive.begin(), agents_.alive.end(), 1));
}

double World::temperature(int site) const {
    return params_.ambient + sites_.heat[site] / params_.heat_capacity;
}

double World::allocation_flops(int a) const { return agents_.share[a] * params_.compute.budget_flops; }

double World::e_full(int a) const { return allocation_flops(a) * params_.compute.energy_per_flop; }

double World::total_shares() const {
    double s = 0;
    for (double x : agents_.share) s += x;
    for (double x : sites_.salvage) s += x;
    return s;
}

// ---------------------------------------------------------------------------
// physics phase

void World::agents_physics() {
    const BodyParams& bp = params_.body;
    for (int a = 0; a < params_.max_agents; ++a) {
        if (!agents_.alive[a]) continue;
        const int s = agents_.site[a];
        const double T = temperature(s);
        const double alloc = allocation_flops(a);
        const double flops = agents_.flops_used[a];
        const double frac = alloc > 0 ? flops / alloc : 0.0;

        // Pay the drain. Every unit paid becomes heat at the agent's host
        // (while migrating: the origin host, which is where its process still runs).
        const Drain d = compute_drain(bp, T, e_full(a), agents_.wear_rev[a] + agents_.wear_irr[a],
                                      agents_.energy[a], flops * params_.compute.energy_per_flop);
        const double paid = std::min(d.total(), agents_.energy[a]);
        agents_.energy[a] -= paid;
        agents_.last_drain[a] = paid;
        cur_.drained += paid;
        cur_.flops += flops;
        add_heat(s, paid);

        agents_.wear_irr[a] += bp.irr_wear_rate;
        agents_.wear_rev[a] += reversible_wear_increment(bp, T, frac);
        ++agents_.age[a];
        agents_.flops_used[a] = 0;

        if (agents_.energy[a] <= 0.0) {  // zero energy means death (4.5)
            kill(a);
            continue;
        }
        if (agents_.dest[a] >= 0 && --agents_.transit_left[a] <= 0) {
            agents_.site[a] = agents_.dest[a];
            agents_.dest[a] = -1;
            agents_.transit_left[a] = 0;
        }
    }
}

void World::apply_inflow(const Environment& env) {
    const double scale = std::max(0.0, env.inflow_scale);
    for (int i = 0; i < graph_.n_sites(); ++i) {
        if (!sites_.is_power[i]) continue;
        const double arriving = params_.inflow_total * scale * sites_.inflow_share[i];
        // Compute free space first, then store min(arriving, space). Adding first and
        // clamping afterwards can leave the stock 1 ulp above the cap through rounding.
        const double space = std::max(0.0, sites_.energy_cap[i] - sites_.energy[i]);
        const double stored = std::min(arriving, space);
        sites_.energy[i] += stored;
        cur_.inflow += arriving;
        cur_.spilled += arriving - stored;  // power that arrives at a full host is lost
    }
}

void World::shed_heat(const Environment& env) {
    // Newton cooling toward ambient: each tick a fixed fraction of excess heat leaves.
    const double r = std::clamp(params_.shed_rate * std::max(0.0, env.shed_scale), 0.0, 1.0);
    for (double& h : sites_.heat) {
        const double out = h * r;
        h -= out;
        cur_.heat_shed += out;
    }
}

void World::tick(const Environment& env) {
    agents_physics();   // uses this tick's temperatures, before shedding
    apply_inflow(env);
    shed_heat(env);

    last_ = cur_;
    total_.inflow += cur_.inflow;
    total_.spilled += cur_.spilled;
    total_.harvested += cur_.harvested;
    total_.endowed += cur_.endowed;
    total_.drained += cur_.drained;
    total_.heat_added += cur_.heat_added;
    total_.heat_shed += cur_.heat_shed;
    total_.flops += cur_.flops;
    total_.deaths += cur_.deaths;
    total_.births += cur_.births;
    cur_ = {};
    ++tick_;
}

std::uint64_t World::state_hash() const {
    Fnv1a f;
    const std::uint64_t gh = graph_.hash();
    f.pod(gh);
    f.pod(tick_);
    f.pod(next_id_);
    f.vec(sites_.energy);
    f.vec(sites_.energy_cap);
    f.vec(sites_.inflow_share);
    f.vec(sites_.heat);
    f.vec(sites_.salvage);
    f.vec(sites_.is_power);
    f.vec(agents_.alive);
    f.vec(agents_.id);
    f.vec(agents_.energy);
    f.vec(agents_.share);
    f.vec(agents_.wear_rev);
    f.vec(agents_.wear_irr);
    f.vec(agents_.age);
    f.vec(agents_.site);
    f.vec(agents_.dest);
    f.vec(agents_.transit_left);
    f.vec(agents_.flops_used);
    f.vec(agents_.last_drain);
    for (const EnergyLedger* l : {&cur_, &last_, &total_}) f.pod(*l);
    return f.h;
}

}  // namespace silsoc
