#pragma once
// Per-agent life records: what an agent did, gained and spent, since its birth.
//
// Measurement only. No rule of the world and no observation reads them, and they are not
// part of the world state or its hash: a run is bit-identical whatever is measured.
// The energy and share columns are complete books (tested):
//   born_energy + sum(in_*) - sum(out_*)                         == energy held now
//   born_share + reclaimed + received - gave - to_children - worn == share held now

namespace silsoc {

// Energy flows. Also kept as a fading sum over the recent past (half-life 50 ticks), which
// at death shows what used up the agent's last energy.
#define SILSOC_ENERGY_FLOWS(X) \
    X(in_harvest) X(in_gifts) X(in_theft) \
    X(out_body) X(out_wear) X(out_leak) X(out_thinking) X(out_learning) X(out_fighting) \
    X(out_repair) X(out_reclaiming) X(out_birth_cost) X(out_to_children) X(out_gifts) X(out_robbed)

#define SILSOC_LIFE_COLUMNS(X) \
    X(born_energy) X(born_share) X(share_reclaimed) X(share_received) X(share_gave) \
    X(share_to_children) X(share_worn) X(share_at_death) \
    X(flops_owned) X(flops_thinking) X(flops_learning) X(flops_fighting) \
    X(ticks) X(ticks_migrating) X(ticks_learning) \
    X(decisions) X(children) X(failed_births) X(harvest_asked) X(damage_taken) X(damage_dealt) \
    X(did_noop) X(did_harvest) X(did_move) X(did_give) X(did_maintain) X(did_reclaim) \
    X(did_reproduce) X(did_take) X(did_attack) X(did_guard) \
    X(failed_noop) X(failed_harvest) X(failed_move) X(failed_give) X(failed_maintain) \
    X(failed_reclaim) X(failed_reproduce) X(failed_take) X(failed_attack) X(failed_guard)

namespace tally {
enum Column : int {
#define X(name) name,
    SILSOC_ENERGY_FLOWS(X)
    kFlows,                    // number of energy flows
    kBeforeRest = kFlows - 1,  // the next column continues right after the flows
    SILSOC_LIFE_COLUMNS(X)
#undef X
    kColumns
};
}  // namespace tally

// Why a birth request failed (the first reason that applies).
#define SILSOC_BIRTH_FAILS(X) \
    X(parent_unavailable) X(parent_poor) X(world_full) X(memory_full) X(child_poor) X(child_slow)
namespace birth_fail {
enum Reason : int {
#define X(name) name,
    SILSOC_BIRTH_FAILS(X)
#undef X
    kReasons
};
}  // namespace birth_fail

// The latest decision of each agent.
#define SILSOC_DECISION_COLUMNS(X) \
    X(tick) X(seen_tick) X(verb) X(target) X(item) X(qty) X(ok)
namespace decision {
enum Column : int {
#define X(name) name,
    SILSOC_DECISION_COLUMNS(X)
#undef X
    kColumns
};
}  // namespace decision

}  // namespace silsoc
