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
    src/bindings.cpp
    src/bindings_circuit.cpp
    src/bindings_fusion.cpp
    src/bindings_graphcode.cpp
    src/circuit.cpp
    src/fusion_decoder.cpp
    src/graphcode.cpp
    src/graphsim.cpp
    src/lc_equivalence.cpp
    src/loccliff.cpp
    src/loss_decoder.cpp
    src/loss_linear.cpp
    src/loss_state.cpp
    src/stabilizer.cpp
)

# Build the Python module
pybind11_add_module(_core MODULE ${SOURCES})

install(TARGETS _core DESTINATION "graphsim")
