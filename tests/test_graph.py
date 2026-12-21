import math

import pytest

from silsoc import _core


def make(seed, **kw):
    p = _core.GraphParams()
    p.seed = seed
    for k, v in kw.items():
        setattr(p, k, v)
    return _core.generate_graph(p)


SEEDS = list(range(20))


def test_same_seed_gives_identical_graph():
    assert make(123).hash() == make(123).hash()


def test_different_seeds_give_different_graphs():
    assert len({make(s).hash() for s in SEEDS}) == len(SEEDS)


@pytest.mark.parametrize("seed", SEEDS)
def test_connected(seed):
    assert make(seed).is_connected()


@pytest.mark.parametrize("seed", SEEDS)
def test_degree_cap(seed):
    g = make(seed)
    assert max(g.degree(i) for i in range(g.n_sites)) <= 6


@pytest.mark.parametrize("seed", SEEDS)
def test_no_self_loops_or_duplicates(seed):
    edges = [(a, b) for a, b, _ in make(seed).edges]
    assert all(a < b for a, b in edges)
    assert len(set(edges)) == len(edges)


def test_travel_ticks_follow_length():
    g = make(9, speed=0.05)
    for (a, b, length), t in zip(g.edges, g.travel_ticks):
        assert t == max(1, math.ceil(length / 0.05))
        assert length == pytest.approx(math.dist((g.x[a], g.y[a]), (g.x[b], g.y[b])))


def test_graph_is_reasonably_dense():
    # A degree cap of 6 is pointless if almost every site has degree 1 or 2:
    # agents need real route choices. Mean degree should be well above a tree's (~2).
    degs = []
    for s in SEEDS:
        g = make(s)
        degs += [g.degree(i) for i in range(g.n_sites)]
    mean = sum(degs) / len(degs)
    assert 3.5 <= mean <= 6.0, mean
