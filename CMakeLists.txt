cmake_minimum_required(VERSION 3.26)
project(silsoc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Core simulator library (pure C++, no Python) -------------------------
# Everything physical lives here so it can be unit-tested without Python.
add_library(silsoc_core STATIC
    sim/src/version.cpp
    sim/src/rng.cpp
    sim/src/graph.cpp
    sim/src/world.cpp
    sim/src/world_actions.cpp
    sim/src/physiology.cpp
)
target_include_directories(silsoc_core PUBLIC sim/include)
if(MSVC)
    # /fp:precise + no fast-math: bit-identical floating point is a requirement (determinism).
    target_compile_options(silsoc_core PUBLIC /Zc:__cplusplus PRIVATE /W4 /permissive- /fp:precise)
else()
    target_compile_options(silsoc_core PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
endif()
set_target_properties(silsoc_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- Python bindings --------------------------------------------------------
if(SKBUILD)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_core NB_STATIC sim/bindings/silsoc_py.cpp)
    target_link_libraries(_core PRIVATE silsoc_core)
    install(TARGETS _core LIBRARY DESTINATION silsoc)
endif()
