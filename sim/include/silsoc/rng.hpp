#pragma once
// Deterministic, compiler-independent random numbers.
//
// Every bit produced here is fully specified by this file, so the same seed gives
// the same world on MSVC, GCC and Clang. Do NOT use <random> distributions in the
// simulator: their algorithms are implementation-defined.
#include <cstdint>

namespace silsoc {

// SplitMix64: used only to expand a seed into generator state.
constexpr std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Subsystem stream ids. Append new ones at the end; never renumber.
enum class Stream : std::uint64_t {
    Graph = 1,
    Sites = 2,
    Agents = 3,
    Chemistry = 4,
    Actions = 5,
};

// xoshiro256** (Blackman & Vigna, 2018).
class Rng {
public:
    // A generator for (world seed, subsystem). Different streams are independent,
    // so adding draws in one subsystem never shifts another.
    Rng(std::uint64_t seed, Stream stream) {
        std::uint64_t x = seed ^ (static_cast<std::uint64_t>(stream) * 0xD1B54A32D192ED03ull);
        for (auto& w : s_) w = splitmix64(x);
    }

    std::uint64_t next_u64() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform in [0, 1) with 53 random bits.
    double uniform01() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }

    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform01(); }

    // Uniform integer in [0, n), unbiased (Lemire's rejection method).
    std::uint64_t below(std::uint64_t n);

    // Raw state, for state hashing (a generator mid-stream is part of world state).
    const std::uint64_t* state() const { return s_; }
    std::uint64_t* state() { return s_; }  // restoring a checkpoint

private:
    static constexpr std::uint64_t rotl(std::uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    std::uint64_t s_[4];
};

}  // namespace silsoc
