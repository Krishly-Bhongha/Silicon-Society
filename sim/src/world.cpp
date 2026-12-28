#include "silsoc/world.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include "silsoc/hash.hpp"
#include "silsoc/rng.hpp"

namespace silsoc {

World::World(const WorldParams& p)
    : params_(p), graph_(generate_graph(p.graph)), rng_actions_(p.graph.seed, Stream::Actions) {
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
    agents_.decision_cost.assign(m, 0.0);
    agents_.progress.assign(m, 0.0);
    agents_.decided.assign(m, 0);
    agents_.reclaim_request.assign(m, 0.0);
    agents_.harvest_request.assign(m, 0.0);
    agents_.recv_energy.assign(m, 0.0);
    agents_.recv_share.assign(m, 0.0);
    agents_.repro_mode.assign(m, 0);
    agents_.offer_to.assign(m, 0);
    agents_.offer_expiry.assign(m, -1);
    agents_.offer_frac.assign(m, 0.0);
    agents_.parent_a.assign(m, 0);
    agents_.parent_b.assign(m, 0);
    agents_.child_mem.assign(m, 0.0);
    agents_.guard_flops.assign(m, 0.0);
    agents_.guard_until.assign(m, -1);
    agents_.recv_damage.assign(m, 0.0);
    agents_.stolen.assign(m, 0.0);
    agents_.kin_tag.assign(static_cast<std::size_t>(m) * layout::kKinDims, 0.0f);
    measures_.life.assign(m * tally::kColumns, 0.0);
    measures_.recent.assign(m * tally::kFlows, 0.0);
    measures_.flow.assign(m * tally::kFlows, 0.0);
    measures_.decision.assign(m * decision::kColumns, -1);
    measures_.total.assign(tally::kColumns, 0.0);
    measures_.birth_fails.assign(birth_fail::kReasons, 0);
    measures_.thinking.assign(m, 0.0);
    measures_.fighting.assign(m, 0.0);

    using namespace layout;
    obs_.assign(m * kEntities * kFeatures, 0.0f);
    obs_mask_.assign(m * kEntities, 0);
    obs_ids_.assign(m * kEntities, 0);
    obs_nbr_host_.assign(m * kMaxNbr, -1);
    obs_agent_slot_.assign(m * kMaxAgents, -1);
    act_verb_.assign(m, 0);
    act_target_.assign(m, 0);
    act_qty_.assign(m, 0);
    act_item_.assign(m, 0);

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
    if (genesis_done_) {
        throw std::logic_error("spawn_agent: the share supply is closed after genesis "
                               "(new agents come from reproduction, step 10)");
    }
    if (site < 0 || site >= graph_.n_sites()) throw std::out_of_range("spawn_agent: bad site");
    if (energy < 0 || energy > params_.body.store_max) {
        throw std::invalid_argument("spawn_agent: energy must be in [0, store_max]");
    }
    if (share < 0 || total_shares() + share > 1.0 + 1e-12) {
        throw std::invalid_argument("spawn_agent: total shares would exceed 1");
    }
    const int slot = free_slot();
    if (slot < 0) return -1;
    init_slot(slot, site, energy, share);
    cur_.endowed += energy;
    return slot;
}

int World::free_slot() const {
    for (int a = 0; a < params_.max_agents; ++a) {
        if (!agents_.alive[a]) return a;
    }
    return -1;  // the world is full (population cap)
}

void World::init_slot(int slot, int site, double energy, double share) {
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
    agents_.decision_cost[slot] = 0;
    agents_.progress[slot] = 0;
    agents_.decided[slot] = 0;
    agents_.reclaim_request[slot] = 0;
    agents_.harvest_request[slot] = 0;
    agents_.recv_energy[slot] = 0;
    agents_.recv_share[slot] = 0;
    agents_.repro_mode[slot] = 0;
    agents_.offer_to[slot] = 0;
    agents_.offer_expiry[slot] = -1;
    agents_.offer_frac[slot] = 0;
    agents_.parent_a[slot] = 0;
    agents_.parent_b[slot] = 0;
    agents_.child_mem[slot] = 0;
    agents_.guard_flops[slot] = 0;
    agents_.guard_until[slot] = -1;
    agents_.recv_damage[slot] = 0;
    agents_.stolen[slot] = 0;
    std::fill_n(agents_.kin_tag.begin() + static_cast<std::size_t>(slot) * layout::kKinDims,
                layout::kKinDims, 0.0f);
    clear_observation(slot);
    const auto s = static_cast<std::size_t>(slot);  // a new life starts with empty records
    std::fill_n(measures_.life.begin() + s * tally::kColumns, tally::kColumns, 0.0);
    std::fill_n(measures_.recent.begin() + s * tally::kFlows, tally::kFlows, 0.0);
    std::fill_n(measures_.flow.begin() + s * tally::kFlows, tally::kFlows, 0.0);
    std::fill_n(measures_.decision.begin() + s * decision::kColumns, decision::kColumns, -1);
    measures_.thinking[s] = measures_.fighting[s] = 0;
    book(slot, tally::born_energy, energy);
    book(slot, tally::born_share, share);
}

void World::set_repro_mode(int a, int mode) {
    if (a < 0 || a >= params_.max_agents) throw std::out_of_range("set_repro_mode: bad agent");
    if (mode != 0 && mode != 1) throw std::invalid_argument("set_repro_mode: mode must be 0 or 1");
    agents_.repro_mode[a] = static_cast<std::uint8_t>(mode);
}

void World::set_kin_tag(int a, const float* tag) {
    if (a < 0 || a >= params_.max_agents) throw std::out_of_range("set_kin_tag: bad agent");
    std::copy_n(tag, layout::kKinDims,
                agents_.kin_tag.begin() + static_cast<std::size_t>(a) * layout::kKinDims);
}

void World::set_child_mem(int a, double bytes) {
    if (a < 0 || a >= params_.max_agents) throw std::out_of_range("set_child_mem: bad agent");
    if (!(bytes >= 0)) throw std::invalid_argument("set_child_mem: bytes must be >= 0");
    agents_.child_mem[a] = bytes;
}

void World::close_genesis() {
    // The share supply closes: whatever was not handed out becomes salvage, spread
    // evenly over all hosts. From now on shares are only ever moved, never minted.
    double owned = 0, salv = 0;
    for (double x : agents_.share) owned += x;
    for (double x : sites_.salvage) salv += x;
    const double unissued = std::max(0.0, 1.0 - owned - salv);
    const int n = graph_.n_sites();
    for (double& s : sites_.salvage) s += unissued / n;
    genesis_done_ = true;
}

void World::kill(int a) {
    // Death (4.3): the agent's whole share becomes unowned salvage at its host.
    sites_.salvage[agents_.site[a]] += agents_.share[a];
    cur_.share_to_salvage += agents_.share[a];
    book(a, tally::share_at_death, agents_.share[a]);
    agents_.share[a] = 0;
    agents_.progress[a] = 0;
    agents_.decided[a] = 0;
    agents_.reclaim_request[a] = 0;
    agents_.harvest_request[a] = 0;
    clear_observation(a);  // masked rows must never hold stale data (9.1)
    agents_.energy[a] = 0;
    agents_.alive[a] = 0;
    agents_.dest[a] = -1;
    agents_.transit_left[a] = 0;
    agents_.flops_used[a] = 0;
    agents_.offer_to[a] = 0;
    agents_.offer_expiry[a] = -1;
    ++cur_.deaths;
}

// ---------------------------------------------------------------------------
// agent-phase actions

double World::agent_harvest(int a, double amount) {
    if (!valid_agent(a) || agents_.dest[a] >= 0 || amount <= 0) return 0.0;  // migrating: no work
    const double space = std::max(0.0, params_.body.store_max - agents_.energy[a]);
    agents_.harvest_request[a] = std::min(space, agents_.harvest_request[a] + amount);
    return agents_.harvest_request[a];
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

double World::request_reclaim(int a, double share) {
    if (!valid_agent(a) || agents_.dest[a] >= 0 || share <= 0) return 0.0;
    const double cap = params_.compute.reclaim_rate;
    agents_.reclaim_request[a] = std::min(cap, agents_.reclaim_request[a] + share);
    return agents_.reclaim_request[a];
}

void World::set_decision_cost(int a, double flops) {
    if (a < 0 || a >= params_.max_agents) throw std::out_of_range("set_decision_cost: bad agent");
    agents_.decision_cost[a] = std::max(0.0, flops);
}

// ---------------------------------------------------------------------------
// think phase: slow thinking (4.2)

void World::think() {
    if (!genesis_done_) close_genesis();
    if (thought_this_tick_) throw std::logic_error("think() called twice in one tick");

    // Who is at each host right now (ascending slot order). Built once; think() does
    // not move agents, so every observation this tick sees the same snapshot.
    std::vector<std::vector<int>> at_site(graph_.n_sites());
    for (int a = 0; a < params_.max_agents; ++a) {
        if (agents_.alive[a]) at_site[agents_.site[a]].push_back(a);
    }

    for (int a = 0; a < params_.max_agents; ++a) {
        agents_.decided[a] = 0;
        if (!agents_.alive[a] || agents_.dest[a] >= 0) continue;  // migrating: progress pauses
        // A new decision begins: snapshot what the agent perceives now. It will act on
        // this snapshot when the decision completes, however many ticks that takes.
        if (agents_.progress[a] == 0.0) {
            observe(a, at_site);
            measures_.decision[static_cast<std::size_t>(a) * decision::kColumns + decision::seen_tick] = tick_;
        }
        const double need = agents_.decision_cost[a] - agents_.progress[a];
        const double room = std::max(0.0, allocation_flops(a) - agents_.flops_used[a]);
        if (room >= need) {
            // Decision completes this tick. The rest of this tick's allocation stays free
            // for other work (learning, step 9); unused capacity expires at tick end.
            agents_.flops_used[a] += need;
            agents_.progress[a] = 0;
            agents_.decided[a] = 1;
            ++cur_.decisions;
            measures_.thinking[a] += need;
            book(a, tally::decisions, 1);
        } else {
            // Not enough this tick: spend the whole allocation on the decision
            // (real work in progress, not banked capacity).
            agents_.flops_used[a] += room;
            agents_.progress[a] += room;
            measures_.thinking[a] += room;
        }
    }
    thought_this_tick_ = true;
}

void World::resolve_reclaims() {
    // Simultaneous resolution: requests at a host are scaled down proportionally when
    // they exceed the salvage there, so slot order never decides who wins.
    const int n = graph_.n_sites();
    std::vector<double> requested(n, 0.0);
    for (int a = 0; a < params_.max_agents; ++a) {
        if (agents_.alive[a] && agents_.reclaim_request[a] > 0) {
            requested[agents_.site[a]] += agents_.reclaim_request[a];
        }
    }
    // Snapshot availability BEFORE anyone takes: reading the live pool inside the loop
    // would let earlier slots shrink later slots' fraction (slot-order bias).
    const std::vector<double> avail = sites_.salvage;
    const double cost = params_.compute.reclaim_energy_per_share;
    for (int a = 0; a < params_.max_agents; ++a) {
        const double req = agents_.reclaim_request[a];
        agents_.reclaim_request[a] = 0;
        if (!agents_.alive[a] || req <= 0) continue;
        const int s = agents_.site[a];
        double got = requested[s] > avail[s] ? req * (avail[s] / requested[s]) : req;
        if (cost > 0) got = std::min(got, agents_.energy[a] / cost);  // pay for what you get
        got = std::min(got, sites_.salvage[s]);                      // rounding guard
        if (got <= 0) continue;
        const double pay = got * cost;
        sites_.salvage[s] -= got;
        agents_.share[a] += got;
        agents_.energy[a] -= pay;
        cur_.share_reclaimed += got;
        book(a, tally::share_reclaimed, got);
        book(a, tally::out_reclaiming, pay);
        cur_.reclaim_energy += pay;
        cur_.drained += pay;  // reclaim work is drained energy and becomes heat here
        add_heat(s, pay);
    }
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
    // Snapshot: drains paid in this loop heat the host, and reading the live temperature
    // would make later slots pay more than earlier ones (slot-order bias).
    std::vector<double> temps(graph_.n_sites());
    for (int s = 0; s < graph_.n_sites(); ++s) temps[s] = temperature(s);
    for (int a = 0; a < params_.max_agents; ++a) {
        if (!agents_.alive[a]) continue;
        const int s = agents_.site[a];
        const double T = temps[s];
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
        {   // records: the drain split by purpose (an agent that runs dry pays every part
            // in proportion), and the compute split by use (learning is what is left)
            const double part = d.total() > 0 ? paid / d.total() : 0.0;
            const double w = agents_.wear_rev[a] + agents_.wear_irr[a];
            const double body = d.idle / (1.0 + bp.wear_a * w);
            const double think = measures_.thinking[a], fight = measures_.fighting[a];
            double learn = flops - think - fight;
            if (learn < 1e-9 * flops) learn = 0;  // rounding of the subtraction
            const double price = params_.compute.energy_per_flop * part;
            book(a, tally::out_body, body * part);
            book(a, tally::out_wear, (d.idle - body) * part);
            book(a, tally::out_leak, d.leak * part);
            book(a, tally::out_thinking, think * price);
            book(a, tally::out_learning, learn * price);
            book(a, tally::out_fighting, fight * price);
            book(a, tally::flops_owned, alloc);
            book(a, tally::flops_thinking, think);
            book(a, tally::flops_learning, learn);
            book(a, tally::flops_fighting, fight);
            book(a, tally::ticks, 1);
            if (agents_.dest[a] >= 0) book(a, tally::ticks_migrating, 1);
            if (learn > 0) book(a, tally::ticks_learning, 1);
            measures_.thinking[a] = measures_.fighting[a] = 0;
            static const double fade = std::pow(0.5, 1.0 / 50.0);
            for (int c = 0; c < tally::kFlows; ++c) {
                const auto i = static_cast<std::size_t>(a) * tally::kFlows + c;
                measures_.recent[i] = measures_.recent[i] * fade + measures_.flow[i];
                measures_.flow[i] = 0;
            }
        }

        // Worn hardware loses compute: a fraction of the share becomes salvage here (4.3).
        const double w = agents_.wear_rev[a] + agents_.wear_irr[a];
        const double lost = agents_.share[a] * std::min(1.0, params_.compute.wear_share_loss * w);
        agents_.share[a] -= lost;
        book(a, tally::share_worn, lost);
        sites_.salvage[s] += lost;
        cur_.share_to_salvage += lost;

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
    if (!genesis_done_) close_genesis();
    resolve_harvests();  // before gifts, so gift space accounts for harvested energy
    resolve_gifts();
    resolve_reclaims();
    resolve_strikes();  // before births: a parent cannot dodge a theft by budding
    resolve_births();   // after transfers, before physics: children pay drain this tick
    agents_physics();   // uses this tick's temperatures, before shedding
    apply_inflow(env);
    shed_heat(env);
    std::fill(agents_.decided.begin(), agents_.decided.end(), std::uint8_t{0});
    thought_this_tick_ = false;
    acted_this_tick_ = false;

    last_ = cur_;
    total_.inflow += cur_.inflow;
    total_.spilled += cur_.spilled;
    total_.harvested += cur_.harvested;
    total_.endowed += cur_.endowed;
    total_.drained += cur_.drained;
    total_.heat_added += cur_.heat_added;
    total_.heat_shed += cur_.heat_shed;
    total_.flops += cur_.flops;
    total_.reclaim_energy += cur_.reclaim_energy;
    total_.share_to_salvage += cur_.share_to_salvage;
    total_.share_reclaimed += cur_.share_reclaimed;
    total_.given_energy += cur_.given_energy;
    total_.given_share += cur_.given_share;
    total_.maintain_energy += cur_.maintain_energy;
    total_.birth_cost += cur_.birth_cost;
    total_.born_energy += cur_.born_energy;
    total_.born_share += cur_.born_share;
    total_.failed_births += cur_.failed_births;
    total_.taken_energy += cur_.taken_energy;
    total_.damage += cur_.damage;
    total_.conflict_flops += cur_.conflict_flops;
    total_.takes += cur_.takes;
    total_.attacks += cur_.attacks;
    total_.guards += cur_.guards;
    total_.escaped += cur_.escaped;
    total_.deaths += cur_.deaths;
    total_.births += cur_.births;
    total_.decisions += cur_.decisions;
    total_.actions += cur_.actions;
    total_.invalid_actions += cur_.invalid_actions;
    cur_ = {};
    ++tick_;
}

// ---------------------------------------------------------------------------
// state: hashing and checkpoints. Lists of structs go field by field: padding bytes are
// indeterminate and must never be hashed or stored.

namespace {

struct HashArchive {
    Fnv1a f;
    template <class T> void operator()(T& v) { f.pod(v); }
    template <class T> void fixed(std::vector<T>& v) { f.vec(v); }
    template <class T, class Fn> void list(std::vector<T>& v, Fn fields) {
        std::uint64_t n = v.size();
        f.pod(n);
        for (T& x : v) fields(x);
    }
};

struct SaveArchive {
    std::vector<std::uint8_t> out;
    void bytes(const void* p, std::size_t n) {
        const auto* c = static_cast<const std::uint8_t*>(p);
        out.insert(out.end(), c, c + n);
    }
    template <class T> void operator()(T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&v, sizeof v);
    }
    template <class T> void fixed(std::vector<T>& v) {
        std::uint64_t n = v.size();
        (*this)(n);
        bytes(v.data(), n * sizeof(T));
    }
    template <class T, class Fn> void list(std::vector<T>& v, Fn fields) {
        std::uint64_t n = v.size();
        (*this)(n);
        for (T& x : v) fields(x);
    }
};

struct LoadArchive {
    const std::uint8_t* p;
    std::size_t left;
    void bytes(void* dst, std::size_t n) {
        if (n > left) throw std::runtime_error("load_state: truncated state");
        if (n) std::memcpy(dst, p, n);
        p += n;
        left -= n;
    }
    template <class T> void operator()(T& v) { bytes(&v, sizeof v); }
    // Fixed-size buffers are copied in place: Python holds zero-copy views of them.
    template <class T> void fixed(std::vector<T>& v) {
        std::uint64_t n = 0;
        (*this)(n);
        if (n != v.size()) throw std::runtime_error("load_state: buffer size differs");
        bytes(v.data(), n * sizeof(T));
    }
    template <class T, class Fn> void list(std::vector<T>& v, Fn fields) {
        std::uint64_t n = 0;
        (*this)(n);
        if (n > left) throw std::runtime_error("load_state: truncated state");
        v.assign(n, T{});
        for (T& x : v) fields(x);
    }
};

constexpr std::uint64_t kStateMagic = 0x3157434F534C4953ull;  // "SILSOCW1"
static_assert(sizeof(EnergyLedger) % 8 == 0);  // doubles and int64s only: no padding

}  // namespace

template <class Ar>
void World::visit_state(Ar& ar) {
    ar(tick_);
    ar(next_id_);
    ar.fixed(sites_.energy);
    ar.fixed(sites_.energy_cap);
    ar.fixed(sites_.inflow_share);
    ar.fixed(sites_.heat);
    ar.fixed(sites_.salvage);
    ar.fixed(sites_.is_power);
    ar.fixed(agents_.alive);
    ar.fixed(agents_.id);
    ar.fixed(agents_.energy);
    ar.fixed(agents_.share);
    ar.fixed(agents_.wear_rev);
    ar.fixed(agents_.wear_irr);
    ar.fixed(agents_.age);
    ar.fixed(agents_.site);
    ar.fixed(agents_.dest);
    ar.fixed(agents_.transit_left);
    ar.fixed(agents_.flops_used);
    ar.fixed(agents_.last_drain);
    ar.fixed(agents_.decision_cost);
    ar.fixed(agents_.progress);
    ar.fixed(agents_.decided);
    ar.fixed(agents_.reclaim_request);
    ar.fixed(agents_.harvest_request);
    ar.fixed(agents_.recv_energy);
    ar.fixed(agents_.recv_share);
    ar.fixed(agents_.repro_mode);
    ar.fixed(agents_.offer_to);
    ar.fixed(agents_.offer_expiry);
    ar.fixed(agents_.offer_frac);
    ar.fixed(agents_.parent_a);
    ar.fixed(agents_.parent_b);
    ar.fixed(agents_.child_mem);
    ar.fixed(agents_.guard_flops);
    ar.fixed(agents_.guard_until);
    ar.fixed(agents_.recv_damage);
    ar.fixed(agents_.stolen);
    ar.fixed(agents_.kin_tag);
    ar(memory_free_);
    ar(genesis_done_);
    ar(thought_this_tick_);
    ar(acted_this_tick_);
    for (int i = 0; i < 4; ++i) ar(rng_actions_.state()[i]);
    ar.fixed(obs_);
    ar.fixed(obs_mask_);
    ar.fixed(obs_ids_);
    ar.fixed(obs_nbr_host_);
    ar.fixed(obs_agent_slot_);
    ar.fixed(act_verb_);
    ar.fixed(act_target_);
    ar.fixed(act_qty_);
    ar.fixed(act_item_);
    for (auto* l : {&gifts_pending_, &gifts_last_}) {
        ar.list(*l, [&](Gift& g) { ar(g.from); ar(g.to); ar(g.energy); ar(g.share); });
    }
    for (auto* l : {&strikes_pending_, &strikes_last_}) {
        ar.list(*l, [&](Strike& s) {
            ar(s.from); ar(s.to); ar(s.attack); ar(s.flops); ar(s.energy); ar(s.damage);
        });
    }
    ar.list(births_pending_, [&](BirthRequest& r) { ar(r.a); ar(r.b); ar(r.frac_a); ar(r.frac_b); });
    ar.list(births_last_, [&](Birth& b) {
        ar(b.child); ar(b.parent_a); ar(b.parent_b); ar(b.energy); ar(b.share);
    });
    for (EnergyLedger* l : {&cur_, &last_, &total_}) ar(*l);
}

std::uint64_t World::state_hash() const {
    HashArchive ar;
    ar.f.pod(graph_.hash());
    const_cast<World*>(this)->visit_state(ar);  // HashArchive only reads
    return ar.f.h;
}

template <class Ar>
void World::visit_measures(Ar& ar) {
    ar.fixed(measures_.life);
    ar.fixed(measures_.recent);
    ar.fixed(measures_.decision);
    ar.fixed(measures_.total);
    ar.fixed(measures_.birth_fails);
}

std::vector<std::uint8_t> World::save_measures() const {
    SaveArchive ar;
    const_cast<World*>(this)->visit_measures(ar);  // SaveArchive only reads
    return std::move(ar.out);
}

void World::load_measures(const std::uint8_t* data, std::size_t size) {
    if (size != save_measures().size()) throw std::runtime_error("load_measures: wrong size");
    LoadArchive ar{data, size};
    visit_measures(ar);
}

std::vector<std::uint64_t> World::state_header() const {
    using namespace layout;
    return {kStateMagic, graph_.hash(), static_cast<std::uint64_t>(params_.max_agents),
            static_cast<std::uint64_t>(kEntities), static_cast<std::uint64_t>(kFeatures),
            static_cast<std::uint64_t>(kKinDims), static_cast<std::uint64_t>(sizeof(EnergyLedger))};
}

std::vector<std::uint8_t> World::save_state() const {
    SaveArchive ar;
    for (std::uint64_t h : state_header()) ar(h);
    const_cast<World*>(this)->visit_state(ar);  // SaveArchive only reads
    Fnv1a sum;
    sum.bytes(ar.out.data(), ar.out.size());
    ar(sum.h);
    return std::move(ar.out);
}

void World::load_state(const std::uint8_t* data, std::size_t size) {
    // Check everything first, so a bad file cannot leave a half-loaded world.
    const std::vector<std::uint64_t> want = state_header();
    if (size < (want.size() + 1) * 8) throw std::runtime_error("load_state: truncated state");
    Fnv1a sum;
    sum.bytes(data, size - 8);
    std::uint64_t stored = 0;
    std::memcpy(&stored, data + size - 8, 8);
    if (stored != sum.h) throw std::runtime_error("load_state: damaged state (checksum)");
    LoadArchive ar{data, size - 8};
    for (std::uint64_t w : want) {
        std::uint64_t h = 0;
        ar(h);
        if (h != w) throw std::runtime_error("load_state: state is from another world (graph, size or layout)");
    }
    visit_state(ar);
    if (ar.left != 0) throw std::runtime_error("load_state: unexpected extra data");
}

}  // namespace silsoc
