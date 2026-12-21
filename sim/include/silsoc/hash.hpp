#pragma once
// FNV-1a: a simple, fully specified 64-bit hash for determinism checks
// ("same seed + same trace => identical state hash"). Not cryptographic.
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace silsoc {

struct Fnv1a {
    std::uint64_t h = 0xCBF29CE484222325ull;

    void bytes(const void* p, std::size_t n) {
        const auto* c = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < n; ++i) {
            h ^= c[i];
            h *= 0x100000001B3ull;
        }
    }
    // Plain-data value. Only use for types without padding bytes (padding is garbage).
    template <class T>
    void pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&v, sizeof v);
    }
    template <class T>
    void vec(const std::vector<T>& v) {
        const std::uint64_t n = v.size();
        pod(n);
        if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
    }
};

}  // namespace silsoc
