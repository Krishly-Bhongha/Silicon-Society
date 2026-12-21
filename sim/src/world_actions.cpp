// Observations (what an agent perceives) and actions (what it can do), step 7.
//
// Design rules:
//  - An observation row is a snapshot taken when a decision BEGINS (slow thinking means
//    agents may act on stale information). We remember what each row referred to, so
//    a target chosen from the snapshot means the same host/agent at apply time, or the
//    action fails as invalid. It never silently hits whoever occupies the slot now.
//  - Contested resources (host energy, salvage, a receiver's store space) are resolved
//    simultaneously from snapshots in tick(), so slot order never decides who wins.
//  - Masked rows are all zeros: empty entities never leak data (9.1).
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "silsoc/world.hpp"

namespace silsoc {

using namespace layout;

namespace {
inline float f(double x) { return static_cast<float>(x); }
}  // namespace

void World::clear_observation(int a) {
    const auto base = static_cast<std::size_t>(a);
    std::fill_n(obs_.begin() + base * kEntities * kFeatures, kEntities * kFeatures, 0.0f);
    std::fill_n(obs_mask_.begin() + base * kEntities, kEntities, std::uint8_t{0});
    std::fill_n(obs_ids_.begin() + base * kEntities, kEntities, std::uint64_t{0});
    std::fill_n(obs_nbr_host_.begin() + base * kMaxNbr, kMaxNbr, -1);
    std::fill_n(obs_agent_slot_.begin() + base * kMaxAgents, kMaxAgents, -1);
}

void World::observe(int a, const std::vector<std::vector<int>>& at_site) {
    clear_observation(a);
    const auto base = static_cast<std::size_t>(a);
    float* rows = &obs_[base * kEntities * kFeatures];
    std::uint8_t* mask = &obs_mask_[base * kEntities];
    std::uint64_t* ids = &obs_ids_[base * kEntities];
    auto row = [&](int k) { return rows + k * kFeatures; };
    const int s = agents_.site[a];
    const BodyParams& bp = params_.body;

    // ---- self: own energy and integrity are observable (4.7) ----
    {
        float* r = row(kSelf);
        mask[kSelf] = 1;
        ids[kSelf] = agents_.id[a];
        r[kTypeSelf] = 1.0f;
        r[kSelfEnergy] = f(agents_.energy[a] / bp.store_max);
        r[kSelfShare] = f(agents_.share[a] * kShareNorm);
        r[kSelfWearRev] = f(agents_.wear_rev[a]);
        r[kSelfWearIrr] = f(agents_.wear_irr[a]);
        r[kSelfAge] = f(static_cast<double>(agents_.age[a]) / kAgeNorm);
        r[kSelfDrain] = f(agents_.last_drain[a] / kDrainNorm);
        const double alloc = allocation_flops(a);
        const double cost = agents_.decision_cost[a];
        double ticks = 0.0;
        if (cost > 0) ticks = alloc > 0 ? std::ceil(cost / alloc) : 100.0;
        r[kSelfThinkTicks] = f(std::min(ticks, 100.0) / 10.0);
        r[kSelfRecvEnergy] = f(agents_.recv_energy[a] / kGiftNorm);
        r[kSelfRecvShare] = f(agents_.recv_share[a] * kShareNorm);
    }

    // ---- hosts: the current one and up to 6 neighbours ----
    auto write_host = [&](float* r, int h, int travel) {
        r[kHostIsPower] = sites_.is_power[h] ? 1.0f : 0.0f;
        r[kHostEnergy] = f(sites_.energy[h] / kHostEnergyNorm);
        r[kHostCap] = f(sites_.energy_cap[h] / kHostEnergyNorm);
        r[kHostInflow] = f(sites_.inflow_share[h] * params_.n_power_sites);
        r[kHostTemp] = f((temperature(h) - params_.ambient) / 60.0);
        r[kHostSalvage] = f(sites_.salvage[h] * kShareNorm);
        r[kHostCrowd] = f(static_cast<double>(at_site[h].size()) / 8.0);
        r[kHostTravel] = f(travel / 4.0);
    };
    mask[kHost] = 1;
    row(kHost)[kTypeHost] = 1.0f;
    write_host(row(kHost), s, 0);

    int n = 0;
    for (int k = graph_.offsets[s]; k < graph_.offsets[s + 1] && n < kMaxNbr; ++k, ++n) {
        const int h = graph_.nbr[k];
        float* r = row(kNbr0 + n);
        mask[kNbr0 + n] = 1;
        r[kTypeNbr] = 1.0f;
        write_host(r, h, graph_.travel_ticks[graph_.nbr_edge[k]]);
        obs_nbr_host_[base * kMaxNbr + n] = h;
    }

    // ---- co-located agents (at most 8; random subset when more are present) ----
    std::vector<int> others;
    others.reserve(at_site[s].size());
    for (int j : at_site[s]) {
        if (j != a) others.push_back(j);
    }
    if (static_cast<int>(others.size()) > kMaxAgents) {
        for (int i = 0; i < kMaxAgents; ++i) {  // partial Fisher-Yates, deterministic stream
            const auto j = i + static_cast<int>(rng_actions_.below(others.size() - i));
            std::swap(others[i], others[j]);
        }
        others.resize(kMaxAgents);
    }
    for (int i = 0; i < static_cast<int>(others.size()); ++i) {
        const int j = others[i];
        float* r = row(kAgent0 + i);
        mask[kAgent0 + i] = 1;
        ids[kAgent0 + i] = agents_.id[j];
        obs_agent_slot_[base * kMaxAgents + i] = j;
        r[kTypeAgent] = 1.0f;
        r[kAgentAge] = f(static_cast<double>(agents_.age[j]) / kAgeNorm);
        r[kAgentWear] = f(agents_.wear_rev[j] + agents_.wear_irr[j]);
        r[kAgentMigrating] = agents_.dest[j] >= 0 ? 1.0f : 0.0f;
        double ge = 0, gs = 0;
        for (const Gift& g : gifts_last_) {
            if (g.from == j && g.to == a) {
                ge += g.energy;
                gs += g.share;
            }
        }
        r[kAgentGaveEnergy] = f(ge / kGiftNorm);
        r[kAgentGaveShare] = f(gs * kShareNorm);
    }
}

// ---------------------------------------------------------------------------
// actions

void World::apply_actions() {
    if (!thought_this_tick_) throw std::logic_error("apply_actions() called before think()");
    if (acted_this_tick_) throw std::logic_error("apply_actions() called twice in one tick");
    for (int a = 0; a < params_.max_agents; ++a) {
        if (agents_.alive[a] && agents_.decided[a]) apply_one(a);
    }
    // Reset to Noop so a stale action is never applied twice.
    std::fill(act_verb_.begin(), act_verb_.end(), 0);
    std::fill(act_target_.begin(), act_target_.end(), 0);
    std::fill(act_qty_.begin(), act_qty_.end(), 0);
    std::fill(act_item_.begin(), act_item_.end(), 0);
    acted_this_tick_ = true;
}

void World::apply_one(int a) {
    const int verb = act_verb_[a];
    if (verb == static_cast<int>(Verb::Noop)) return;
    const int qty = act_qty_[a];
    if (verb < 0 || verb >= static_cast<int>(Verb::Count) || qty < 0 || qty >= kQtyBins) {
        ++cur_.invalid_actions;
        return;
    }
    const double frac = kQtyFrac[qty];
    const int target = act_target_[a];
    bool ok = true;
    switch (static_cast<Verb>(verb)) {
        case Verb::Harvest: {
            const double space = std::max(0.0, params_.body.store_max - agents_.energy[a]);
            agent_harvest(a, frac * space);
            break;
        }
        case Verb::Move: {
            const int n = target - kNbr0;
            const int h = (n >= 0 && n < kMaxNbr) ? obs_nbr_host_[static_cast<std::size_t>(a) * kMaxNbr + n] : -1;
            ok = h >= 0 && start_move(a, h);
            break;
        }
        case Verb::Give:
            ok = do_give(a, target, act_item_[a], frac);
            break;
        case Verb::Maintain:
            maintain(a, frac);
            break;
        case Verb::Reclaim:
            request_reclaim(a, frac * params_.compute.reclaim_rate);
            break;
        default:
            ok = false;
    }
    if (ok) {
        ++cur_.actions;
    } else {
        ++cur_.invalid_actions;
    }
}

bool World::do_give(int a, int target_row, int item, double frac) {
    const int i = target_row - kAgent0;
    if (i < 0 || i >= kMaxAgents) return false;
    const auto base = static_cast<std::size_t>(a);
    const int j = obs_agent_slot_[base * kMaxAgents + i];
    if (j < 0) return false;
    // The target must still be the agent seen in the snapshot, here, and not leaving.
    if (!agents_.alive[j] || agents_.id[j] != obs_ids_[base * kEntities + target_row] ||
        agents_.site[j] != agents_.site[a] || agents_.dest[j] >= 0) {
        return false;
    }
    Gift g;
    g.from = a;
    g.to = j;
    if (item == static_cast<int>(Item::Energy)) {
        g.energy = frac * agents_.energy[a];
    } else if (item == static_cast<int>(Item::Share)) {
        g.share = frac * agents_.share[a];
    } else {
        return false;
    }
    gifts_pending_.push_back(g);
    return true;
}

void World::maintain(int a, double frac) {
    const BodyParams& bp = params_.body;
    if (bp.maintain_efficiency <= 0) return;
    const double useful = agents_.wear_rev[a] / bp.maintain_efficiency;  // never overpay
    const double spend = std::min({frac * bp.maintain_max, agents_.energy[a], useful});
    if (spend <= 0) return;
    agents_.energy[a] -= spend;
    agents_.wear_rev[a] = std::max(0.0, agents_.wear_rev[a] - spend * bp.maintain_efficiency);
    cur_.drained += spend;
    cur_.maintain_energy += spend;
    add_heat(agents_.site[a], spend);
}

// ---------------------------------------------------------------------------
// simultaneous resolution (called from tick())

void World::resolve_harvests() {
    const int n = graph_.n_sites();
    std::vector<double> requested(n, 0.0);
    auto eligible = [&](int a) {
        return agents_.alive[a] && agents_.dest[a] < 0 && agents_.harvest_request[a] > 0;
    };
    for (int a = 0; a < params_.max_agents; ++a) {
        if (eligible(a)) requested[agents_.site[a]] += agents_.harvest_request[a];
    }
    const std::vector<double> avail = sites_.energy;  // snapshot before anyone takes
    for (int a = 0; a < params_.max_agents; ++a) {
        const bool ok = eligible(a);
        const double req = agents_.harvest_request[a];
        agents_.harvest_request[a] = 0;
        if (!ok) continue;
        const int s = agents_.site[a];
        double got = requested[s] > avail[s] ? req * (avail[s] / requested[s]) : req;
        got = std::min(got, params_.body.store_max - agents_.energy[a]);
        const double taken = harvest(s, got);  // harvest() also guards the live stock
        agents_.energy[a] += taken;
    }
}

void World::resolve_gifts() {
    std::fill(agents_.recv_energy.begin(), agents_.recv_energy.end(), 0.0);
    std::fill(agents_.recv_share.begin(), agents_.recv_share.end(), 0.0);
    // A receiver's store can only take what fits; if several gifts arrive, each is
    // scaled by the same factor (space snapshot before any transfer).
    std::vector<double> incoming(params_.max_agents, 0.0);
    for (const Gift& g : gifts_pending_) incoming[g.to] += g.energy;
    std::vector<double> scale(params_.max_agents, 1.0);
    for (int r = 0; r < params_.max_agents; ++r) {
        const double space = std::max(0.0, params_.body.store_max - agents_.energy[r]);
        if (incoming[r] > space) scale[r] = incoming[r] > 0 ? space / incoming[r] : 0.0;
    }
    std::vector<Gift> resolved;
    resolved.reserve(gifts_pending_.size());
    for (const Gift& g : gifts_pending_) {
        if (!agents_.alive[g.from] || !agents_.alive[g.to]) continue;
        const double e = std::min(g.energy * scale[g.to], agents_.energy[g.from]);
        const double sh = std::min(g.share, agents_.share[g.from]);
        agents_.energy[g.from] -= e;
        agents_.energy[g.to] += e;
        agents_.share[g.from] -= sh;
        agents_.share[g.to] += sh;
        agents_.recv_energy[g.to] += e;
        agents_.recv_share[g.to] += sh;
        cur_.given_energy += e;
        cur_.given_share += sh;
        resolved.push_back({g.from, g.to, e, sh});
    }
    gifts_last_ = std::move(resolved);
    gifts_pending_.clear();
}

}  // namespace silsoc
