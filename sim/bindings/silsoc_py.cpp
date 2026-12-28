// nanobind module: the only place where C++ meets Python.
// Keep this file thin: it translates types and nothing else.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>

#include "silsoc/graph.hpp"
#include "silsoc/rng.hpp"
#include "silsoc/version.hpp"
#include "silsoc/world.hpp"

namespace nb = nanobind;
using namespace silsoc;

namespace {
// Read-only NumPy view onto a std::vector owned by a C++ object. No copy: the
// array aliases C++ memory, and reference_internal keeps the owner alive.
template <class T>
nb::ndarray<nb::numpy, const T, nb::ndim<1>> view(const std::vector<T>& v) {
    return {v.data(), {v.size()}, nb::handle()};
}
// Writable 1-D view (action buffers: Python writes, C++ reads in apply_actions()).
template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> wview(std::vector<T>& v) {
    return {v.data(), {v.size()}, nb::handle()};
}
// Read-only [n][k] view of a flat table.
template <class T>
nb::ndarray<nb::numpy, const T, nb::ndim<2>> table(const std::vector<T>& v, std::size_t k) {
    return {v.data(), {v.size() / k, k}, nb::handle()};
}
}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Silicon Society simulator core (C++).";

    m.def("build_info", &build_info);

    {
#define X(name) #name,
        const std::vector<std::string> flows = {SILSOC_ENERGY_FLOWS(X)};
        m.attr("LIFE_COLUMNS") = nb::cast(std::vector<std::string>{SILSOC_ENERGY_FLOWS(X) SILSOC_LIFE_COLUMNS(X)});
        m.attr("RECENT_COLUMNS") = nb::cast(flows);
        m.attr("DECISION_COLUMNS") = nb::cast(std::vector<std::string>{SILSOC_DECISION_COLUMNS(X)});
        m.attr("BIRTH_FAILS") = nb::cast(std::vector<std::string>{SILSOC_BIRTH_FAILS(X)});
#undef X
    }

    // Accepts a contiguous 1-D float32 CPU array and fills it in place (zero copy).
    // .noconvert() is essential for every OUTPUT buffer: without it nanobind
    // silently converts e.g. float64 into a temporary float32 copy, C++ writes
    // into the temporary, and the caller's array is never touched.
    m.def(
        "fill_iota",
        [](nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> out, float start) {
            fill_iota({out.data(), out.shape(0)}, start);
        },
        nb::arg("out").noconvert(), nb::arg("start") = 0.0f);

    // ---- RNG (exposed for testing against a reference implementation) ----
    nb::enum_<Stream>(m, "Stream")
        .value("Graph", Stream::Graph)
        .value("Sites", Stream::Sites)
        .value("Agents", Stream::Agents)
        .value("Chemistry", Stream::Chemistry)
        .value("Actions", Stream::Actions);

    nb::class_<Rng>(m, "Rng")
        .def(nb::init<std::uint64_t, Stream>(), nb::arg("seed"), nb::arg("stream"))
        .def("next_u64", &Rng::next_u64)
        .def("uniform01", &Rng::uniform01)
        .def("below", &Rng::below, nb::arg("n"));

    // ---- Graph ----
    nb::class_<GraphParams>(m, "GraphParams")
        .def(nb::init<>())
        .def_rw("seed", &GraphParams::seed)
        .def_rw("n_sites", &GraphParams::n_sites)
        .def_rw("radius", &GraphParams::radius)
        .def_rw("max_degree", &GraphParams::max_degree)
        .def_rw("speed", &GraphParams::speed);

    nb::class_<Graph>(m, "Graph")
        .def_prop_ro("n_sites", &Graph::n_sites)
        .def_ro("x", &Graph::x)
        .def_ro("y", &Graph::y)
        .def_prop_ro("edges",
                     [](const Graph& g) {
                         std::vector<std::tuple<int, int, double>> out;
                         out.reserve(g.edges.size());
                         for (const Edge& e : g.edges) out.emplace_back(e.a, e.b, e.length);
                         return out;
                     })
        .def_ro("travel_ticks", &Graph::travel_ticks)
        .def_ro("offsets", &Graph::offsets)
        .def_ro("nbr", &Graph::nbr)
        .def("degree", &Graph::degree)
        .def("hash", &Graph::hash)
        .def("is_connected", [](const Graph& g) { return is_connected(g); });

    m.def("generate_graph", &generate_graph, nb::arg("params"));

    // ---- World (step 3: hosts, energy, heat; step 4: agent bodies) ----
    nb::class_<BodyParams>(m, "BodyParams")
        .def(nb::init<>())
        .def_rw("store_max", &BodyParams::store_max)
        .def_rw("body_drain", &BodyParams::body_drain)
        .def_rw("rho_cool", &BodyParams::rho_cool)
        .def_rw("rho_hot", &BodyParams::rho_hot)
        .def_rw("t_cool", &BodyParams::t_cool)
        .def_rw("t_hot", &BodyParams::t_hot)
        .def_rw("wear_a", &BodyParams::wear_a)
        .def_rw("self_discharge", &BodyParams::self_discharge)
        .def_rw("irr_wear_rate", &BodyParams::irr_wear_rate)
        .def_rw("rev_wear_rate", &BodyParams::rev_wear_rate)
        .def_rw("heat_wear_coef", &BodyParams::heat_wear_coef)
        .def_rw("maintain_efficiency", &BodyParams::maintain_efficiency)
        .def_rw("maintain_max", &BodyParams::maintain_max);

    nb::class_<ComputeParams>(m, "ComputeParams")
        .def(nb::init<>())
        .def_rw("budget_flops", &ComputeParams::budget_flops)
        .def_rw("energy_per_flop", &ComputeParams::energy_per_flop)
        .def_rw("wear_share_loss", &ComputeParams::wear_share_loss)
        .def_rw("reclaim_rate", &ComputeParams::reclaim_rate)
        .def_rw("reclaim_energy_per_share", &ComputeParams::reclaim_energy_per_share);

    nb::class_<Drain>(m, "Drain")
        .def_ro("idle", &Drain::idle)
        .def_ro("leak", &Drain::leak)
        .def_ro("compute", &Drain::compute)
        .def_prop_ro("total", &Drain::total);
    m.def("idle_fraction", &idle_fraction, nb::arg("params"), nb::arg("temperature"));
    m.def("compute_drain", &compute_drain, nb::arg("params"), nb::arg("temperature"),
          nb::arg("e_full"), nb::arg("wear"), nb::arg("e_held"), nb::arg("e_compute_used"));

    nb::class_<ConflictParams>(m, "ConflictParams")
        .def(nb::init<>())
        .def_rw("enabled", &ConflictParams::enabled)
        .def_rw("toughness", &ConflictParams::toughness)
        .def_rw("take_max", &ConflictParams::take_max)
        .def_rw("attack_wear", &ConflictParams::attack_wear)
        .def_rw("guard_ticks", &ConflictParams::guard_ticks);

    nb::class_<WorldParams>(m, "WorldParams")
        .def(nb::init<>())
        .def_rw("max_agents", &WorldParams::max_agents)
        .def_rw("body", &WorldParams::body)
        .def_rw("compute", &WorldParams::compute)
        .def_rw("birth_cost", &WorldParams::birth_cost)
        .def_rw("offer_ticks", &WorldParams::offer_ticks)
        .def_rw("min_child_energy", &WorldParams::min_child_energy)
        .def_rw("min_child_think", &WorldParams::min_child_think)
        .def_rw("conflict", &WorldParams::conflict)
        .def_rw("graph", &WorldParams::graph)
        .def_rw("n_power_sites", &WorldParams::n_power_sites)
        .def_rw("inflow_total", &WorldParams::inflow_total)
        .def_rw("power_capacity_ticks", &WorldParams::power_capacity_ticks)
        .def_rw("heat_capacity", &WorldParams::heat_capacity)
        .def_rw("shed_rate", &WorldParams::shed_rate)
        .def_rw("ambient", &WorldParams::ambient);

    nb::class_<Environment>(m, "Environment")
        .def(nb::init<>())
        .def("__init__",
             [](Environment* e, double inflow_scale, double shed_scale) {
                 new (e) Environment{inflow_scale, shed_scale};
             },
             nb::arg("inflow_scale") = 1.0, nb::arg("shed_scale") = 1.0)
        .def_rw("inflow_scale", &Environment::inflow_scale)
        .def_rw("shed_scale", &Environment::shed_scale);

    nb::class_<EnergyLedger>(m, "EnergyLedger")
        .def_ro("inflow", &EnergyLedger::inflow)
        .def_ro("spilled", &EnergyLedger::spilled)
        .def_ro("harvested", &EnergyLedger::harvested)
        .def_ro("heat_added", &EnergyLedger::heat_added)
        .def_ro("heat_shed", &EnergyLedger::heat_shed)
        .def_ro("endowed", &EnergyLedger::endowed)
        .def_ro("drained", &EnergyLedger::drained)
        .def_ro("flops", &EnergyLedger::flops)
        .def_ro("reclaim_energy", &EnergyLedger::reclaim_energy)
        .def_ro("share_to_salvage", &EnergyLedger::share_to_salvage)
        .def_ro("share_reclaimed", &EnergyLedger::share_reclaimed)
        .def_ro("deaths", &EnergyLedger::deaths)
        .def_ro("births", &EnergyLedger::births)
        .def_ro("decisions", &EnergyLedger::decisions)
        .def_ro("given_energy", &EnergyLedger::given_energy)
        .def_ro("given_share", &EnergyLedger::given_share)
        .def_ro("maintain_energy", &EnergyLedger::maintain_energy)
        .def_ro("birth_cost", &EnergyLedger::birth_cost)
        .def_ro("born_energy", &EnergyLedger::born_energy)
        .def_ro("born_share", &EnergyLedger::born_share)
        .def_ro("failed_births", &EnergyLedger::failed_births)
        .def_ro("taken_energy", &EnergyLedger::taken_energy)
        .def_ro("damage", &EnergyLedger::damage)
        .def_ro("conflict_flops", &EnergyLedger::conflict_flops)
        .def_ro("takes", &EnergyLedger::takes)
        .def_ro("attacks", &EnergyLedger::attacks)
        .def_ro("guards", &EnergyLedger::guards)
        .def_ro("escaped", &EnergyLedger::escaped)
        .def_ro("actions", &EnergyLedger::actions)
        .def_ro("invalid_actions", &EnergyLedger::invalid_actions);

    // ---- observation / action layout (one source of truth for C++ and the brains) ----
    {
        namespace L = silsoc::layout;
        nb::module_ lm = m.def_submodule("obs_layout", "Observation and action layout.");
#define LAYOUT(name) lm.attr(#name) = L::name
        LAYOUT(kSelf); LAYOUT(kHost); LAYOUT(kNbr0); LAYOUT(kMaxNbr); LAYOUT(kAgent0);
        LAYOUT(kMaxAgents); LAYOUT(kEntities); LAYOUT(kFeatures);
        LAYOUT(kTypeSelf); LAYOUT(kTypeHost); LAYOUT(kTypeNbr); LAYOUT(kTypeAgent);
        LAYOUT(kSelfEnergy); LAYOUT(kSelfShare); LAYOUT(kSelfWearRev); LAYOUT(kSelfWearIrr);
        LAYOUT(kSelfAge); LAYOUT(kSelfDrain); LAYOUT(kSelfThinkTicks); LAYOUT(kSelfRecvEnergy);
        LAYOUT(kSelfRecvShare);
        LAYOUT(kSelfReproMode);
        LAYOUT(kSelfOfferOpen);
        LAYOUT(kSelfConflict); LAYOUT(kSelfDamage); LAYOUT(kSelfStolen); LAYOUT(kSelfGuard);
        LAYOUT(kSelfKin0); LAYOUT(kKinDims);
        LAYOUT(kHostIsPower); LAYOUT(kHostEnergy); LAYOUT(kHostCap); LAYOUT(kHostInflow);
        LAYOUT(kHostTemp); LAYOUT(kHostSalvage); LAYOUT(kHostCrowd); LAYOUT(kHostTravel);
        LAYOUT(kAgentAge); LAYOUT(kAgentWear); LAYOUT(kAgentMigrating); LAYOUT(kAgentGaveEnergy);
        LAYOUT(kAgentGaveShare);
        LAYOUT(kAgentOffersMe);
        LAYOUT(kAgentTookEnergy); LAYOUT(kAgentHurtMe); LAYOUT(kAgentGuarding); LAYOUT(kAgentKin0);
        LAYOUT(kDamageNorm);
        LAYOUT(kShareNorm); LAYOUT(kAgeNorm); LAYOUT(kDrainNorm); LAYOUT(kGiftNorm);
        LAYOUT(kHostEnergyNorm); LAYOUT(kQtyBins);
#undef LAYOUT
        lm.attr("kQtyFrac") = nb::make_tuple(L::kQtyFrac[0], L::kQtyFrac[1], L::kQtyFrac[2], L::kQtyFrac[3]);
        nb::enum_<L::Verb>(lm, "Verb")
            .value("Noop", L::Verb::Noop)
            .value("Harvest", L::Verb::Harvest)
            .value("Move", L::Verb::Move)
            .value("Give", L::Verb::Give)
            .value("Maintain", L::Verb::Maintain)
            .value("Reclaim", L::Verb::Reclaim)
            .value("Reproduce", L::Verb::Reproduce)
            .value("Take", L::Verb::Take)
            .value("Attack", L::Verb::Attack)
            .value("Guard", L::Verb::Guard)
            .value("Count", L::Verb::Count);
        nb::enum_<L::Item>(lm, "Item")
            .value("Energy", L::Item::Energy)
            .value("Share", L::Item::Share);
    }

    constexpr auto ri = nb::rv_policy::reference_internal;
    nb::class_<World> world(m, "World");
    world.def(nb::init<const WorldParams&>(), nb::arg("params"))
        .def("spawn_agent", &World::spawn_agent, nb::arg("site"), nb::arg("energy"), nb::arg("share"))
        .def("agent_harvest", &World::agent_harvest, nb::arg("agent"), nb::arg("amount"))
        .def("start_move", &World::start_move, nb::arg("agent"), nb::arg("to_site"))
        .def("use_compute", &World::use_compute, nb::arg("agent"), nb::arg("flops"))
        // Batched use_compute (learning payments, step 9): granted[i] = use_compute(agents[i],
        // flops[i]), in array order. No Python loop over agents.
        .def("use_compute_many",
             [](World& w, nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> agents,
                nb::ndarray<const double, nb::ndim<1>, nb::c_contig> flops,
                nb::ndarray<double, nb::ndim<1>, nb::c_contig> granted) {
                 const std::size_t n = agents.shape(0);
                 if (flops.shape(0) != n || granted.shape(0) != n) {
                     throw std::invalid_argument("use_compute_many: length mismatch");
                 }
                 for (std::size_t i = 0; i < n; ++i) {
                     granted.data()[i] = w.use_compute(agents.data()[i], flops.data()[i]);
                 }
             },
             nb::arg("agents").noconvert(), nb::arg("flops").noconvert(), nb::arg("granted").noconvert())
        .def("request_reclaim", &World::request_reclaim, nb::arg("agent"), nb::arg("share"))
        .def("set_decision_cost", &World::set_decision_cost, nb::arg("agent"), nb::arg("flops"))
        .def("set_repro_mode", &World::set_repro_mode, nb::arg("agent"), nb::arg("mode"))
        .def("set_kin_tag",
             [](World& w, int agent, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> tag) {
                 if (tag.shape(0) != static_cast<std::size_t>(silsoc::layout::kKinDims)) {
                     throw std::invalid_argument("set_kin_tag: wrong length");
                 }
                 w.set_kin_tag(agent, tag.data());
             },
             nb::arg("agent"), nb::arg("tag"))
        .def("set_child_mem", &World::set_child_mem, nb::arg("agent"), nb::arg("bytes"))
        .def_prop_rw("memory_free", &World::memory_free, &World::set_memory_free)
        // Births resolved in the last tick: list of (child, parent_a, parent_b, energy, share);
        // parent_b = -1 for budding.
        .def_prop_ro("births_last", [](const World& w) {
            nb::list out;
            for (const Birth& b : w.births_last()) {
                out.append(nb::make_tuple(b.child, b.parent_a, b.parent_b, b.energy, b.share));
            }
            return out;
        })
        // Transfers resolved in the last tick: (from, to, energy, share) and
        // (from, to, is_attack, energy, damage).
        .def_prop_ro("gifts_last", [](const World& w) {
            nb::list out;
            for (const Gift& g : w.gifts_last()) out.append(nb::make_tuple(g.from, g.to, g.energy, g.share));
            return out;
        })
        .def_prop_ro("strikes_last", [](const World& w) {
            nb::list out;
            for (const Strike& s : w.strikes_last()) {
                out.append(nb::make_tuple(s.from, s.to, s.attack, s.energy, s.damage));
            }
            return out;
        })
        // Measurements (tally.hpp). Column names: the module's LIFE_COLUMNS and so on.
        .def_prop_ro("life", [](const World& w) { return table(w.measures().life, tally::kColumns); }, ri)
        .def_prop_ro("recent", [](const World& w) { return table(w.measures().recent, tally::kFlows); }, ri)
        .def_prop_ro("decision", [](const World& w) { return table(w.measures().decision, decision::kColumns); }, ri)
        .def_prop_ro("life_total", [](const World& w) { return view(w.measures().total); }, ri)
        .def_prop_ro("birth_fails", [](const World& w) { return view(w.measures().birth_fails); }, ri)
        // (compute committed, victim's guard), in the order of strikes_last
        .def_prop_ro("strike_details_last", [](const World& w) {
            nb::list out;
            for (const auto& s : w.strike_details_last()) out.append(nb::make_tuple(s.flops, s.guard));
            return out;
        })
        .def("save_measures", [](const World& w) {
            const auto s = w.save_measures();
            return nb::bytes(reinterpret_cast<const char*>(s.data()), s.size());
        })
        .def("load_measures", [](World& w, nb::bytes b) {
            w.load_measures(reinterpret_cast<const std::uint8_t*>(b.c_str()), b.size());
        }, nb::arg("data"))
        .def("save_state", [](const World& w) {
            const auto s = w.save_state();
            return nb::bytes(reinterpret_cast<const char*>(s.data()), s.size());
        })
        .def("load_state", [](World& w, nb::bytes b) {
            w.load_state(reinterpret_cast<const std::uint8_t*>(b.c_str()), b.size());
        }, nb::arg("state"))
        .def("think", &World::think)
        .def("apply_actions", &World::apply_actions)
        // Observation buffers: read-only views [max_agents, E, F], [max_agents, E].
        .def_prop_ro("obs",
                     [](World& w) {
                         namespace L = silsoc::layout;
                         return nb::ndarray<nb::numpy, const float, nb::ndim<3>>(
                             w.obs().data(),
                             {static_cast<std::size_t>(w.params().max_agents),
                              static_cast<std::size_t>(L::kEntities),
                              static_cast<std::size_t>(L::kFeatures)},
                             nb::handle());
                     }, ri)
        .def_prop_ro("obs_mask",
                     [](World& w) {
                         return nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>>(
                             w.obs_mask().data(),
                             {static_cast<std::size_t>(w.params().max_agents),
                              static_cast<std::size_t>(silsoc::layout::kEntities)},
                             nb::handle());
                     }, ri)
        .def_prop_ro("obs_ids",
                     [](World& w) {
                         return nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>>(
                             w.obs_ids().data(),
                             {static_cast<std::size_t>(w.params().max_agents),
                              static_cast<std::size_t>(silsoc::layout::kEntities)},
                             nb::handle());
                     }, ri)
        // Action buffers: writable views [max_agents]; read by apply_actions().
        .def_prop_ro("act_verb", [](World& w) { return wview(w.act_verb()); }, ri)
        .def_prop_ro("act_target", [](World& w) { return wview(w.act_target()); }, ri)
        .def_prop_ro("act_qty", [](World& w) { return wview(w.act_qty()); }, ri)
        .def_prop_ro("act_item", [](World& w) { return wview(w.act_item()); }, ri)
        .def_prop_ro("genesis_done", &World::genesis_done)
        .def("harvest", &World::harvest, nb::arg("site"), nb::arg("amount"))
        .def("add_heat", &World::add_heat, nb::arg("site"), nb::arg("heat"))
        .def("tick", &World::tick, nb::arg("env") = Environment{})
        .def("temperature", &World::temperature, nb::arg("site"))
        .def("allocation_flops", &World::allocation_flops, nb::arg("agent"))
        .def("e_full", &World::e_full, nb::arg("agent"))
        .def("total_shares", &World::total_shares)
        .def("state_hash", &World::state_hash)
        .def_prop_ro("n_alive", &World::n_alive)
        .def_prop_ro("tick_count", &World::tick_count)
        .def_prop_ro("params", &World::params, ri)
        .def_prop_ro("graph", &World::graph, ri)
        .def_prop_ro("last_ledger", &World::last_ledger, ri)
        .def_prop_ro("total_ledger", &World::total_ledger, ri);

    // Zero-copy, read-only NumPy views of state columns: w.<name> for hosts,
    // w.agent_<name> for agents.
#define SITE_VIEW(name) \
    world.def_prop_ro(#name, [](const World& w) { return view(w.sites().name); }, ri)
#define AGENT_VIEW(name) \
    world.def_prop_ro("agent_" #name, [](const World& w) { return view(w.agents().name); }, ri)
    SITE_VIEW(energy);
    SITE_VIEW(energy_cap);
    SITE_VIEW(inflow_share);
    SITE_VIEW(heat);
    SITE_VIEW(salvage);
    SITE_VIEW(is_power);
    AGENT_VIEW(alive);
    AGENT_VIEW(id);
    AGENT_VIEW(energy);
    AGENT_VIEW(share);
    AGENT_VIEW(wear_rev);
    AGENT_VIEW(wear_irr);
    AGENT_VIEW(age);
    AGENT_VIEW(site);
    AGENT_VIEW(dest);
    AGENT_VIEW(transit_left);
    AGENT_VIEW(flops_used);
    AGENT_VIEW(last_drain);
    AGENT_VIEW(decision_cost);
    AGENT_VIEW(progress);
    AGENT_VIEW(decided);
    AGENT_VIEW(reclaim_request);
    AGENT_VIEW(harvest_request);
    AGENT_VIEW(recv_energy);
    AGENT_VIEW(recv_share);
    AGENT_VIEW(repro_mode);
    AGENT_VIEW(offer_to);
    AGENT_VIEW(offer_expiry);
    AGENT_VIEW(parent_a);
    AGENT_VIEW(parent_b);
    AGENT_VIEW(child_mem);
    AGENT_VIEW(guard_flops);
    AGENT_VIEW(guard_until);
    AGENT_VIEW(recv_damage);
    AGENT_VIEW(stolen);
    AGENT_VIEW(kin_tag);
#undef SITE_VIEW
#undef AGENT_VIEW
}
