#pragma once
// The world's site graph: a random geometric graph in the unit square with a degree cap.
//
// Interpretation: a site is a HOST (a machine holding energy, heat, salvage, Records);
// an edge is a NETWORK LINK whose length is its latency. "Travel" = migrating an
// agent's process along links; an agent in transit cannot compute.
// This graph is the initial, world-generated network. Agent-built links (later stage)
// will be added on top of it, so code should not assume the edge set is fixed forever.
#include <cstdint>
#include <vector>

namespace silsoc {

struct GraphParams {
    std::uint64_t seed = 0;
    int n_sites = 128;
    double radius = 0.15;      // connection radius for the fill phase (unit square)
    int max_degree = 6;
    double speed = 0.05;       // distance travelled per tick
};

struct Edge {
    int a;                 // a < b always
    int b;
    double length;
};

struct Graph {
    std::vector<double> x, y;          // site positions in [0,1)^2
    std::vector<Edge> edges;           // undirected, sorted by (a, b)
    std::vector<int> travel_ticks;     // per edge, >= 1

    // Compressed adjacency (CSR): neighbours of site i are
    // nbr[offsets[i] .. offsets[i+1]), and nbr_edge gives the edge index.
    std::vector<int> offsets, nbr, nbr_edge;

    int n_sites() const { return static_cast<int>(x.size()); }
    int degree(int i) const { return offsets[i + 1] - offsets[i]; }
    std::uint64_t hash() const;        // FNV-1a over the full state, for determinism tests
};

// Chooses which candidate edges to keep. `candidates` covers every pair of sites,
// sorted by (length, a, b). Pure function of its inputs; see graph.cpp.
std::vector<Edge> select_edges(int n_sites, const std::vector<Edge>& candidates,
                               int max_degree, double radius);

Graph generate_graph(const GraphParams& p);

bool is_connected(const Graph& g);

}  // namespace silsoc
