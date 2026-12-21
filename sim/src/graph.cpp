#include "silsoc/graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <tuple>

#include "silsoc/hash.hpp"
#include "silsoc/rng.hpp"

namespace silsoc {

namespace {

// Union-find (disjoint sets) with path halving and union by size.
// find(i) returns the representative of i's component;
// unite(a, b) merges two components and returns false if they were already one.
struct DisjointSets {
    std::vector<int> parent, size;
    explicit DisjointSets(int n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    bool unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
        return true;
    }
};

}  // namespace

std::vector<Edge> select_edges(int n_sites, const std::vector<Edge>& candidates,
                               int max_degree, double radius) {
    std::vector<Edge> chosen;
    std::vector<int> degree(n_sites, 0);
    DisjointSets dsu(n_sites);

    std::vector<char> taken(candidates.size(), 0);

    auto keep = [&](std::size_t k) {
        const Edge& e = candidates[k];
        chosen.push_back(e);
        ++degree[e.a];
        ++degree[e.b];
        taken[k] = 1;
    };

    // Pass 1, Kruskal: the Euclidean minimum spanning tree guarantees connectivity
    // with the fewest, shortest links. Its max degree in the plane is <= 6, but we
    // still check the cap so a different max_degree (e.g. 3) cannot be violated;
    // with a cap below the MST's needs this pass may leave the graph disconnected,
    // which is_connected() and the tests will report.
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const Edge& e = candidates[k];
        if (degree[e.a] >= max_degree || degree[e.b] >= max_degree) continue;
        if (dsu.unite(e.a, e.b)) keep(k);
        if (static_cast<int>(chosen.size()) == n_sites - 1) break;
    }

    // Pass 2, local fill: add short links (<= radius) while both ends have spare
    // degree. Candidates are sorted, so we can stop at the first one beyond radius.
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const Edge& e = candidates[k];
        if (e.length > radius) break;
        if (taken[k]) continue;
        if (degree[e.a] >= max_degree || degree[e.b] >= max_degree) continue;
        keep(k);
    }
    return chosen;
}

Graph generate_graph(const GraphParams& p) {
    Graph g;
    Rng rng(p.seed, Stream::Graph);
    const int n = p.n_sites;
    g.x.resize(n);
    g.y.resize(n);
    for (int i = 0; i < n; ++i) {
        g.x[i] = rng.uniform01();
        g.y[i] = rng.uniform01();
    }

    // All pairs as candidates: n = 128 gives ~8k pairs, trivial. Sorting by
    // (length, a, b) is a strict total order, so the result is deterministic.
    std::vector<Edge> cand;
    cand.reserve(static_cast<std::size_t>(n) * (n - 1) / 2);
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) {
            const double dx = g.x[a] - g.x[b];
            const double dy = g.y[a] - g.y[b];
            cand.push_back({a, b, std::sqrt(dx * dx + dy * dy)});
        }
    }
    std::sort(cand.begin(), cand.end(), [](const Edge& l, const Edge& r) {
        return std::tie(l.length, l.a, l.b) < std::tie(r.length, r.a, r.b);
    });

    g.edges = select_edges(n, cand, p.max_degree, p.radius);
    std::sort(g.edges.begin(), g.edges.end(), [](const Edge& l, const Edge& r) {
        return std::tie(l.a, l.b) < std::tie(r.a, r.b);
    });

    g.travel_ticks.reserve(g.edges.size());
    for (const Edge& e : g.edges) {
        g.travel_ticks.push_back(std::max(1, static_cast<int>(std::ceil(e.length / p.speed))));
    }

    // Build CSR adjacency.
    g.offsets.assign(n + 1, 0);
    for (const Edge& e : g.edges) {
        ++g.offsets[e.a + 1];
        ++g.offsets[e.b + 1];
    }
    for (int i = 0; i < n; ++i) g.offsets[i + 1] += g.offsets[i];
    g.nbr.resize(g.offsets[n]);
    g.nbr_edge.resize(g.offsets[n]);
    std::vector<int> fill(g.offsets.begin(), g.offsets.end() - 1);
    for (int k = 0; k < static_cast<int>(g.edges.size()); ++k) {
        const Edge& e = g.edges[k];
        g.nbr[fill[e.a]] = e.b;
        g.nbr_edge[fill[e.a]++] = k;
        g.nbr[fill[e.b]] = e.a;
        g.nbr_edge[fill[e.b]++] = k;
    }
    return g;
}

bool is_connected(const Graph& g) {
    const int n = g.n_sites();
    if (n == 0) return true;
    std::vector<char> seen(n, 0);
    std::vector<int> stack{0};
    seen[0] = 1;
    int count = 1;
    while (!stack.empty()) {
        const int i = stack.back();
        stack.pop_back();
        for (int k = g.offsets[i]; k < g.offsets[i + 1]; ++k) {
            const int j = g.nbr[k];
            if (!seen[j]) {
                seen[j] = 1;
                ++count;
                stack.push_back(j);
            }
        }
    }
    return count == n;
}

std::uint64_t Graph::hash() const {
    Fnv1a f;
    f.vec(x);
    f.vec(y);
    for (const Edge& e : edges) {
        f.bytes(&e.a, sizeof e.a);
        f.bytes(&e.b, sizeof e.b);
        f.bytes(&e.length, sizeof e.length);
    }
    f.vec(travel_ticks);
    f.vec(offsets);
    f.vec(nbr);
    f.vec(nbr_edge);
    return f.h;
}

}  // namespace silsoc
