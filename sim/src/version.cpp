#include "silsoc/version.hpp"

namespace silsoc {

std::string build_info() {
    std::string s = "silsoc C++";
#if defined(_MSC_VER)
    s += " | MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    s += " | clang " + std::to_string(__clang_major__);
#elif defined(__GNUC__)
    s += " | gcc " + std::to_string(__GNUC__);
#endif
    s += " | __cplusplus " + std::to_string(__cplusplus);
#if defined(NDEBUG)
    s += " | Release";
#else
    s += " | Debug";
#endif
    return s;
}

void fill_iota(std::span<float> out, float start) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = start + static_cast<float>(i);
    }
}

}  // namespace silsoc
