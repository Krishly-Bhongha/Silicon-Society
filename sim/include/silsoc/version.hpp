#pragma once
#include <cstdint>
#include <span>
#include <string>

namespace silsoc {

// Human-readable build information (compiler, standard, build type).
std::string build_info();

// Write v, v+1, v+2, ... into `out` in place.
// Exists only to prove that Python buffers can be filled by C++ with no copy;
// observation buffers (build step 7) use the same mechanism.
void fill_iota(std::span<float> out, float start);

}  // namespace silsoc
