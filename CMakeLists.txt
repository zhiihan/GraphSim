cmake_minimum_required(VERSION 3.15)
project("graphsim" LANGUAGES CXX)

# The circuit code uses C++17 (std::optional in the bindings).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

include_directories(src)

# Add all source files that contain the method implementations
set(SOURCES
    # core: graph states, local Cliffords, stabilizers
    src/core/bindings.cpp
    src/core/graphsim.cpp
    src/core/lc_equivalence.cpp
    src/core/loccliff.cpp
    src/core/split_decomposition.cpp
    src/core/stabilizer.cpp
    # circuit: Stim-style circuits and frame samplers (never depends on adaptive)
    src/circuit/bindings_circuit.cpp
    src/circuit/circuit.cpp
    # adaptive: graph codes, loss and fusion decoding
    src/adaptive/bindings_concatenated.cpp
    src/adaptive/bindings_fusion.cpp
    src/adaptive/concatenated.cpp
    src/adaptive/bindings_graphcode.cpp
    src/adaptive/fusion_decoder.cpp
    src/adaptive/graphcode.cpp
    src/adaptive/loss_decoder.cpp
    src/adaptive/loss_flips.cpp
    src/adaptive/loss_linear.cpp
    src/adaptive/loss_state.cpp
)

# Build the Python module
pybind11_add_module(_core MODULE ${SOURCES})

install(TARGETS _core DESTINATION "graphsim")
