#pragma once
// Observation and action layout shared by the simulator and the brains (handoff 5.2).
// Exported to Python as silsoc._core.obs_layout so both sides use the same indices.
#include <cstdint>

namespace silsoc::layout {

// ---- entities (rows) ----
inline constexpr int kSelf = 0;
inline constexpr int kHost = 1;            // the agent's current host
inline constexpr int kNbr0 = 2;            // neighbouring hosts: rows 2..7
inline constexpr int kMaxNbr = 6;
inline constexpr int kAgent0 = 8;          // co-located agents: rows 8..15
inline constexpr int kMaxAgents = 8;
inline constexpr int kEntities = 16;
inline constexpr int kFeatures = 32;

// ---- features (columns). Columns 0..3: entity type one-hot (shared encoder) ----
inline constexpr int kTypeSelf = 0, kTypeHost = 1, kTypeNbr = 2, kTypeAgent = 3;

// self row
inline constexpr int kSelfEnergy = 4;      // energy / store_max
inline constexpr int kSelfShare = 5;       // share * kShareNorm
inline constexpr int kSelfWearRev = 6;
inline constexpr int kSelfWearIrr = 7;
inline constexpr int kSelfAge = 8;         // age / kAgeNorm
inline constexpr int kSelfDrain = 9;       // last tick's drain / kDrainNorm
inline constexpr int kSelfThinkTicks = 10; // ticks per decision / 10 (slow-thinking factor)
inline constexpr int kSelfRecvEnergy = 11; // energy received by gifts last tick / kGiftNorm
inline constexpr int kSelfRecvShare = 12;  // share received last tick * kShareNorm
inline constexpr int kSelfReproMode = 13;  // own (heritable) reproduction mode: 0 budding, 1 pairing
inline constexpr int kSelfOfferOpen = 14;  // 1 while my mating offer is open
inline constexpr int kSelfConflict = 15;   // 1 in worlds where hostile verbs exist (condition ON)
inline constexpr int kSelfDamage = 16;     // wear damage received last tick / kDamageNorm
inline constexpr int kSelfStolen = 17;     // energy taken from me last tick / kGiftNorm
inline constexpr int kSelfGuard = 18;      // ticks my guard still holds / 10
inline constexpr int kSelfKin0 = 19;       // own kin tag: 19..22
inline constexpr int kKinDims = 4;

// host and neighbour rows
inline constexpr int kHostIsPower = 4;
inline constexpr int kHostEnergy = 5;      // stock / kHostEnergyNorm
inline constexpr int kHostCap = 6;         // capacity / kHostEnergyNorm
inline constexpr int kHostInflow = 7;      // inflow_share * n_power_sites
inline constexpr int kHostTemp = 8;        // (T - ambient) / 60
inline constexpr int kHostSalvage = 9;     // salvage * kShareNorm
inline constexpr int kHostCrowd = 10;      // agents present / 8
inline constexpr int kHostTravel = 11;     // travel ticks / 4 (0 for the current host)

// co-located agent rows (what is visible about others; energy and share are private)
inline constexpr int kAgentAge = 4;
inline constexpr int kAgentWear = 5;
inline constexpr int kAgentMigrating = 6;
inline constexpr int kAgentGaveEnergy = 7; // energy this agent gave ME last tick / kGiftNorm
inline constexpr int kAgentGaveShare = 8;  // share this agent gave ME last tick * kShareNorm
inline constexpr int kAgentOffersMe = 9;   // 1 if this agent has an open mating offer to ME
inline constexpr int kAgentTookEnergy = 10; // energy this agent took from ME last tick / kGiftNorm
inline constexpr int kAgentHurtMe = 11;     // wear damage this agent did to ME last tick / kDamageNorm
inline constexpr int kAgentGuarding = 12;   // 1 while its guard holds
inline constexpr int kAgentKin0 = 13;       // its visible, heritable kin tag: 13..16

// normalisers (keep features roughly O(1))
inline constexpr double kShareNorm = 50.0;      // average share 1/50 -> 1
inline constexpr double kAgeNorm = 20000.0;
inline constexpr double kDrainNorm = 5.0;
inline constexpr double kGiftNorm = 100.0;
inline constexpr double kDamageNorm = 0.1;
inline constexpr double kHostEnergyNorm = 500.0;

// ---- actions (factored heads) ----
enum class Verb : std::int32_t {
    Noop = 0,
    Harvest = 1,   // request qty fraction of store space from this host
    Move = 2,      // target = neighbour row 2..7
    Give = 3,      // target = agent row 8..15; item energy|share; qty fraction of own
    Maintain = 4,  // spend qty fraction of maintain_max energy to remove reversible wear
    Reclaim = 5,   // request qty fraction of reclaim_rate of salvage here
    // Reproduce (step 10): budding mode: a child with qty fraction of my energy (after the
    // birth cost) and of my share. Pairing mode: target = agent row; opens a mating offer,
    // or accepts that agent's open offer to me (consent = both chose each other).
    Reproduce = 6,
    // Hostile verbs (step 10b): exist only when WorldParams::conflict.enabled.
    Take = 7,      // target = agent row 8..15; commit qty fraction of spare compute to steal energy
    Attack = 8,    // target = agent row 8..15; commit qty fraction of spare compute to add wear
    Guard = 9,     // commit qty fraction of spare compute to resist both for a while
    Count = 10,
};
enum class Item : std::int32_t { Energy = 0, Share = 1, Count = 2 };
inline constexpr int kQtyBins = 4;
inline constexpr double kQtyFrac[kQtyBins] = {0.1, 0.25, 0.5, 1.0};

}  // namespace silsoc::layout
