"""The C++ RNG must match an independent reference implementation bit for bit."""

from silsoc import _core

M64 = (1 << 64) - 1


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return x, z ^ (z >> 31)


def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


class RefXoshiro:
    def __init__(self, seed, stream):
        x = (seed ^ ((stream * 0xD1B54A32D192ED03) & M64)) & M64
        self.s = []
        for _ in range(4):
            x, z = _splitmix64(x)
            self.s.append(z)

    def next_u64(self):
        s = self.s
        result = (_rotl((s[1] * 5) & M64, 7) * 9) & M64
        t = (s[1] << 17) & M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result


def test_matches_reference_implementation():
    for seed in (0, 1, 42, 2**63 + 7):
        for stream in (_core.Stream.Graph, _core.Stream.Agents):
            cpp = _core.Rng(seed, stream)
            ref = RefXoshiro(seed, int(stream.value))
            for _ in range(1000):
                assert cpp.next_u64() == ref.next_u64()


def test_streams_are_independent():
    a = [_core.Rng(7, _core.Stream.Graph).next_u64() for _ in range(1)]
    b = [_core.Rng(7, _core.Stream.Sites).next_u64() for _ in range(1)]
    assert a != b


def test_uniform01_range_and_mean():
    r = _core.Rng(3, _core.Stream.Sites)
    xs = [r.uniform01() for _ in range(100_000)]
    assert min(xs) >= 0.0 and max(xs) < 1.0
    assert abs(sum(xs) / len(xs) - 0.5) < 0.005


def test_below_is_in_range_and_roughly_uniform():
    r = _core.Rng(5, _core.Stream.Actions)
    counts = [0] * 7
    for _ in range(70_000):
        k = r.below(7)
        assert 0 <= k < 7
        counts[k] += 1
    assert all(abs(c - 10_000) < 500 for c in counts)
