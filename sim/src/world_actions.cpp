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
        r[kSelfReproMode] = agents_.repro_mode[a] ? 1.0f : 0.0f;
        r[kSelfOfferOpen] = (agents_.offer_to[a] != 0 && agents_.offer_expiry[a] >= tick_) ? 1.0f : 0.0f;
        r[kSelfConflict] = params_.conflict.enabled ? 1.0f : 0.0f;
        r[kSelfDamage] = f(agents_.recv_damage[a] / kDamageNorm);
        r[kSelfStolen] = f(agents_.stolen[a] / kGiftNorm);
        r[kSelfGuard] = guarding(a) ? f(static_cast<double>(agents_.guard_until[a] - tick_ + 1) / 10.0) : 0.0f;
        std::copy_n(&agents_.kin_tag[base * kKinDims], kKinDims, r + kSelfKin0);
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
        r[kAgentOffersMe] = (agents_.offer_to[j] == agents_.id[a] && agents_.offer_expiry[j] >= tick_) ? 1.0f : 0.0f;
        double te = 0, dm = 0;
        for (const Strike& k : strikes_last_) {
            if (k.from == j && k.to == a) {
                te += k.energy;
                dm += k.damage;
            }
        }
        r[kAgentTookEnergy] = f(te / kGiftNorm);
        r[kAgentHurtMe] = f(dm / kDamageNorm);
        r[kAgentGuarding] = guarding(j) ? 1.0f : 0.0f;
        std::copy_n(&agents_.kin_tag[static_cast<std::size_t>(j) * kKinDims], kKinDims, r + kAgentKin0);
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
    const int qty = act_qty_[a];
    const auto book_decision = [&](bool ok) {
        const auto base = static_cast<std::size_t>(a);
        std::int64_t* d = &measures_.decision[base * decision::kColumns];
        const int row = act_target_[a];
        std::int64_t whom = -1;  // Move: a host; Give, Take, Attack, Reproduce: an agent's id
        if (verb == static_cast<int>(Verb::Move)) {
            if (row >= kNbr0 && row < kNbr0 + kMaxNbr) whom = obs_nbr_host_[base * kMaxNbr + row - kNbr0];
        } else if (row >= kAgent0 && row < kAgent0 + kMaxAgents) {
            whom = static_cast<std::int64_t>(obs_ids_[base * kEntities + row]);
        }
        d[decision::tick] = tick_;
        d[decision::verb] = verb;
        d[decision::target] = whom;
        d[decision::item] = act_item_[a];
        d[decision::qty] = qty;
        d[decision::ok] = ok;
        if (verb < 0 || verb >= static_cast<int>(Verb::Count)) return;
        book(a, static_cast<tally::Column>(tally::did_noop + verb), 1);
        if (!ok) book(a, static_cast<tally::Column>(tally::failed_noop + verb), 1);
    };
    if (verb == static_cast<int>(Verb::Noop)) {
        book_decision(true);
        return;
    }
    if (verb < 0 || verb >= static_cast<int>(Verb::Count) || qty < 0 || qty >= kQtyBins) {
        ++cur_.invalid_actions;
        book_decision(false);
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
        case Verb::Reproduce:
            ok = do_reproduce(a, target, frac);
            break;
        case Verb::Take:
            ok = do_strike(a, target, false, frac);
            break;
        case Verb::Attack:
            ok = do_strike(a, target, true, frac);
            break;
        case Verb::Guard:
            ok = do_guard(a, frac);
            break;
        default:
            ok = false;
    }
    book_decision(ok);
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

bool World::do_reproduce(int a, int target_row, double frac) {
    if (agents_.dest[a] >= 0) return false;  // a migrating process cannot fork
    if (agents_.repro_mode[a] == 0) {        // budding: one parent
        births_pending_.push_back({a, -1, frac, 0.0});
        return true;
    }
    // Pairing: the target must still be the agent seen in the snapshot, here, not leaving.
    const int i = target_row - kAgent0;
    if (i < 0 || i >= kMaxAgents) return false;
    const auto base = static_cast<std::size_t>(a);
    const int j = obs_agent_slot_[base * kMaxAgents + i];
    if (j < 0 || !agents_.alive[j] || agents_.id[j] != obs_ids_[base * kEntities + target_row] ||
        agents_.site[j] != agents_.site[a] || agents_.dest[j] >= 0) {
        return false;
    }
    if (agents_.offer_to[j] == agents_.id[a] && agents_.offer_expiry[j] >= tick_) {
        // j offered to mate with me and I choose j: consent on both sides -> a birth.
        births_pending_.push_back({j, a, agents_.offer_frac[j], frac});
        agents_.offer_to[j] = 0;
        agents_.offer_expiry[j] = -1;
        agents_.offer_to[a] = 0;
        agents_.offer_expiry[a] = -1;
        return true;
    }
    // Otherwise open (or replace) my offer to j; j must choose me within offer_ticks.
    agents_.offer_to[a] = agents_.id[j];
    agents_.offer_expiry[a] = tick_ + params_.offer_ticks;
    agents_.offer_frac[a] = frac;
    return true;
}

bool World::do_strike(int a, int target_row, bool attack, double frac) {
    if (!params_.conflict.enabled) return false;
    const int i = target_row - kAgent0;
    if (i < 0 || i >= kMaxAgents) return false;
    const auto base = static_cast<std::size_t>(a);
    const int j = obs_agent_slot_[base * kMaxAgents + i];
    if (j < 0 || !agents_.alive[j] || agents_.id[j] != obs_ids_[base * kEntities + target_row] ||
        agents_.site[j] != agents_.site[a]) {
        return false;
    }
    // Whether the victim is leaving is judged in resolve_strikes(), when everybody has
    // acted: checking here would let slot order decide who gets away.
    const double p = use_compute(a, frac * (allocation_flops(a) - agents_.flops_used[a]));
    if (p <= 0) return false;  // no spare compute: nothing to strike with
    cur_.conflict_flops += p;
    measures_.fighting[a] += p;
    strikes_pending_.push_back({a, j, attack, p, 0.0, 0.0});
    return true;
}

bool World::do_guard(int a, double frac) {
    if (!params_.conflict.enabled) return false;
    const double g = use_compute(a, frac * (allocation_flops(a) - agents_.flops_used[a]));
    if (g <= 0) return false;
    cur_.conflict_flops += g;
    measures_.fighting[a] += g;
    ++cur_.guards;
    agents_.guard_flops[a] = g;  // replaces any earlier guard
    agents_.guard_until[a] = tick_ + params_.conflict.guard_ticks - 1;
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
    book(a, tally::out_repair, spend);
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
        book(a, tally::harvest_asked, req);
        book(a, tally::in_harvest, taken);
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
        book(g.from, tally::out_gifts, e);
        book(g.to, tally::in_gifts, e);
        book(g.from, tally::share_gave, sh);
        book(g.to, tally::share_received, sh);
        cur_.given_share += sh;
        resolved.push_back({g.from, g.to, e, sh});
    }
    gifts_last_ = std::move(resolved);
    gifts_pending_.clear();
}

void World::resolve_strikes() {
    // All strikes of a tick land at once: sizes come from a snapshot of every store, so
    // slot order never matters (two agents may even rob each other). When several thieves
    // want more than a victim holds, they share it in proportion.
    std::fill(agents_.recv_damage.begin(), agents_.recv_damage.end(), 0.0);
    std::fill(agents_.stolen.begin(), agents_.stolen.end(), 0.0);
    strikes_last_.clear();
    strike_details_last_.clear();
    if (strikes_pending_.empty()) return;
    const ConflictParams& c = params_.conflict;
    const std::vector<double> held = agents_.energy;
    std::vector<double> wanted(params_.max_agents, 0.0);
    for (Strike& k : strikes_pending_) {
        if (!agents_.alive[k.from] || !agents_.alive[k.to] || agents_.dest[k.to] >= 0) {
            ++cur_.escaped;  // started migrating this tick or earlier: the compute is wasted
            continue;
        }
        const double g = guarding(k.to) ? agents_.guard_flops[k.to] : 0.0;
        const double s = k.flops / (k.flops + g + c.toughness);
        if (k.attack) {
            k.damage = s * c.attack_wear;
        } else {
            const double space = std::max(0.0, params_.body.store_max - held[k.from]);
            k.energy = std::min(s * c.take_max, space);
            wanted[k.to] += k.energy;
        }
        strikes_last_.push_back(k);
        strike_details_last_.push_back({k.flops, g});
    }
    for (Strike& k : strikes_last_) {
        if (k.attack) {
            agents_.wear_rev[k.to] += k.damage;
            agents_.recv_damage[k.to] += k.damage;
            cur_.damage += k.damage;
            book(k.to, tally::damage_taken, k.damage);
            book(k.from, tally::damage_dealt, k.damage);
            ++cur_.attacks;
        } else {
            if (wanted[k.to] > held[k.to]) k.energy *= held[k.to] / wanted[k.to];
            k.energy = std::min(k.energy, agents_.energy[k.to]);  // rounding guard
            agents_.energy[k.to] -= k.energy;
            agents_.energy[k.from] += k.energy;
            agents_.stolen[k.to] += k.energy;
            cur_.taken_energy += k.energy;
            book(k.to, tally::out_robbed, k.energy);
            book(k.from, tally::in_theft, k.energy);
            ++cur_.takes;
        }
    }
    strikes_pending_.clear();
}

void World::birth_failed(const BirthRequest& r, birth_fail::Reason why) {
    ++cur_.failed_births;
    ++measures_.birth_fails[why];
    book(r.a, tally::failed_births, 1);
    if (r.b >= 0) book(r.b, tally::failed_births, 1);
}

void World::resolve_births() {
    // In queue order (agent slot order). Each parent takes part in at most one birth per
    // tick. A birth needs a free slot (population cap), parents alive, not migrating,
    // together, and able to pay their part of the birth cost; otherwise it fails and
    // costs nothing. Energy and share move from parents to the child (conserved); the
    // birth cost becomes heat at the host.
    births_last_.clear();
    std::vector<std::uint8_t> used(params_.max_agents, 0);
    const double store_max = params_.body.store_max;
    for (const BirthRequest& r : births_pending_) {
        const int ps[2] = {r.a, r.b};
        const double fr[2] = {r.frac_a, r.frac_b};
        const int np = r.b >= 0 ? 2 : 1;
        const double cost_each = params_.birth_cost / np;
        const int site = agents_.site[r.a];
        bool ok = true, present = true;  // `present` only names the reason of a failure
        for (int k = 0; k < np; ++k) {
            const int p = ps[k];
            present = present && agents_.alive[p] && !used[p] && agents_.dest[p] < 0 && agents_.site[p] == site;
            ok = ok && agents_.alive[p] && !used[p] && agents_.dest[p] < 0 &&
                 agents_.site[p] == site && agents_.energy[p] >= cost_each;
        }
        const double mem = r.b >= 0 ? std::max(agents_.child_mem[r.a], agents_.child_mem[r.b])
                                    : agents_.child_mem[r.a];
        const int slot = ok ? free_slot() : -1;
        if (!ok || slot < 0 || mem > memory_free_) {
            birth_failed(r, !present ? birth_fail::parent_unavailable
                            : !ok    ? birth_fail::parent_poor
                            : slot < 0 ? birth_fail::world_full
                                       : birth_fail::memory_full);
            continue;
        }
        double e[2] = {0, 0}, sh[2] = {0, 0}, e_total = 0, sh_total = 0;
        for (int k = 0; k < np; ++k) {
            const int p = ps[k];
            e[k] = fr[k] * (agents_.energy[p] - cost_each);
            sh[k] = fr[k] * agents_.share[p];
            e_total += e[k];
            sh_total += sh[k];
        }
        // Minimum viable child, checked before anything moves (see WorldParams).
        const double think = r.b >= 0
            ? std::max(agents_.decision_cost[r.a], agents_.decision_cost[r.b])
            : agents_.decision_cost[r.a];
        if (e_total < params_.min_child_energy ||
            sh_total * params_.compute.budget_flops < params_.min_child_think * think) {
            birth_failed(r, e_total < params_.min_child_energy ? birth_fail::child_poor : birth_fail::child_slow);
            continue;
        }
        const double scale = e_total > store_max ? store_max / e_total : 1.0;  // child's store
        e_total = 0;
        for (int k = 0; k < np; ++k) {
            const int p = ps[k];
            e[k] *= scale;
            agents_.energy[p] -= cost_each + e[k];
            agents_.share[p] -= sh[k];
            e_total += e[k];
            used[p] = 1;
            book(p, tally::out_birth_cost, cost_each);
            book(p, tally::out_to_children, e[k]);
            book(p, tally::share_to_children, sh[k]);
            book(p, tally::children, 1);
            cur_.drained += cost_each;
            cur_.birth_cost += cost_each;
            add_heat(site, cost_each);
        }
        init_slot(slot, site, e_total, sh_total);
        memory_free_ -= mem;
        agents_.parent_a[slot] = agents_.id[r.a];
        agents_.parent_b[slot] = r.b >= 0 ? agents_.id[r.b] : 0;
        agents_.child_mem[slot] = agents_.child_mem[r.a];  // until the pool sets the child's own
        agents_.repro_mode[slot] = agents_.repro_mode[r.a];  // Python sets the inherited mode
        agents_.decision_cost[slot] = agents_.decision_cost[r.a];
        std::copy_n(agents_.kin_tag.begin() + static_cast<std::size_t>(r.a) * kKinDims, kKinDims,
                    agents_.kin_tag.begin() + static_cast<std::size_t>(slot) * kKinDims);
        used[slot] = 1;  // a newborn does not reproduce in its birth tick
        cur_.born_energy += e_total;
        cur_.born_share += sh_total;
        ++cur_.births;
        births_last_.push_back({slot, r.a, r.b, e_total, sh_total});
    }
    births_pending_.clear();
}

}  // namespace silsoc
