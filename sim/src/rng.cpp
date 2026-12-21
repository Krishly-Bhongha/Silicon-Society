#include "silsoc/rng.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace silsoc {

namespace {
// Full 64x64 -> 128-bit multiply, returning the high and low halves.
inline std::uint64_t mul_hi_lo(std::uint64_t a, std::uint64_t b, std::uint64_t& lo) {
#if defined(_MSC_VER)
    std::uint64_t hi;
    lo = _umul128(a, b, &hi);
    return hi;
#else
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
    lo = static_cast<std::uint64_t>(p);
    return static_cast<std::uint64_t>(p >> 64);
#endif
}
}  // namespace

std::uint64_t Rng::below(std::uint64_t n) {
    if (n == 0) return 0;
    std::uint64_t lo;
    std::uint64_t hi = mul_hi_lo(next_u64(), n, lo);
    if (lo < n) {
        const std::uint64_t threshold = (0 - n) % n;
        while (lo < threshold) hi = mul_hi_lo(next_u64(), n, lo);
    }
    return hi;
}

}  // namespace silsoc
