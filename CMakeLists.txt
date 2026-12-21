cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(_ROCKETSIM_AUTO_CUDA_ARCHS ON)
endif()
project(RocketSim-CUDA VERSION 0.1.9 LANGUAGES CXX CUDA)

# C++20 and CUDA standards
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Options
option(ROCKETSIM_BUILD_TESTS "Build unit tests, differential harness, and benchmarks" ON)

# CUDA Architectures (Turing sm_75, Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120)
if(_ROCKETSIM_AUTO_CUDA_ARCHS)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120" CACHE STRING "CUDA architectures" FORCE)
    else()
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
        message(STATUS "CUDA ${CMAKE_CUDA_COMPILER_VERSION} < 12.8: omitting sm_120 (Blackwell)")
    endif()
    message(STATUS "Auto-selected CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
    list(FILTER CMAKE_CUDA_ARCHITECTURES EXCLUDE REGEX "^120")
    message(STATUS "CUDA ${CMAKE_CUDA_COMPILER_VERSION} < 12.8: filtered out sm_120; using CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
endif()

# Strict IEEE-754 Numerical Precision Invariants
if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --fmad=false --prec-div=true --prec-sqrt=true -ftz=false -allow-unsupported-compiler -Xcompiler=/std:c++20,/utf-8,/permissive-,/Zc:__cplusplus,/EHsc")
else()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --fmad=false --prec-div=true --prec-sqrt=true -ftz=false")
endif()

find_package(CUDAToolkit REQUIRED)

# -----------------------------------------------------------------------------
# Target 1: rocketsim_cpu (Ground Truth Oracle Library — only needed for tests/benchmarks)
# -----------------------------------------------------------------------------
if(ROCKETSIM_BUILD_TESTS)
    set(ROCKETSIM_CPU_SOURCES
        src/BulletLink.cpp
        src/CollisionMeshFile/CollisionMeshFile.cpp
        src/Math/Math.cpp
        src/Math/MathTypes/MathTypes.cpp
        src/RocketSim.cpp
        src/Sim/Arena/Arena.cpp
        src/Sim/Arena/ArenaConfig/ArenaConfig.cpp
        src/Sim/Arena/DropshotTiles/DropshotTiles.cpp
        src/Sim/Ball/Ball.cpp
        src/Sim/BallHitInfo/BallHitInfo.cpp
        src/Sim/BallPredTracker/BallPredTracker.cpp
        src/Sim/BoostPad/BoostPad.cpp
        src/Sim/BoostPad/BoostPadGrid/BoostPadGrid.cpp
        src/Sim/Car/Car.cpp
        src/Sim/Car/CarConfig/CarConfig.cpp
        src/Sim/GameEventTracker/GameEventTracker.cpp
        src/Sim/MutatorConfig/MutatorConfig.cpp
        src/Sim/PhysState/PhysState.cpp
        src/Sim/btVehicleRL/btVehicleRL.cpp
    )
    file(GLOB_RECURSE BULLET3_SOURCES "libsrc/bullet3-3.24/*.cpp")

    add_library(rocketsim_cpu STATIC ${ROCKETSIM_CPU_SOURCES} ${BULLET3_SOURCES})
    add_library(RocketSim::CPU ALIAS rocketsim_cpu)

    target_include_directories(rocketsim_cpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libsrc/bullet3-3.24>
    )
endif()

# -----------------------------------------------------------------------------
# Target 2: rocketsim_cuda_core (GPU Physics & SoA Memory Engine)
# -----------------------------------------------------------------------------
set(ROCKETSIM_CUDA_SOURCES
    src/cuda/sim_context.cu
    src/cuda/step_kernel.cu
)

add_library(rocketsim_cuda_core STATIC ${ROCKETSIM_CUDA_SOURCES})
add_library(RocketSim::CUDA ALIAS rocketsim_cuda_core)
set_target_properties(rocketsim_cuda_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(rocketsim_cuda_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(rocketsim_cuda_core PUBLIC
    CUDA::cudart
)

# -----------------------------------------------------------------------------
# Target 3: _rocketsim_cuda (Nanobind Python Module with DLPack Zero-Copy)
# -----------------------------------------------------------------------------
find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
list(APPEND CMAKE_PREFIX_PATH "${nanobind_ROOT}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_rocketsim_cuda
    NB_DOMAIN rocketsim_cuda
    src/bindings/nanobind_module.cpp
)

target_include_directories(_rocketsim_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(_rocketsim_cuda PRIVATE
    rocketsim_cuda_core
    CUDA::cudart
)

install(TARGETS _rocketsim_cuda
    LIBRARY DESTINATION rocketsim_cuda
    RUNTIME DESTINATION rocketsim_cuda
)

# -----------------------------------------------------------------------------
# Differential Harness, Unit Tests & Benchmarks (optional for wheel builds)
# -----------------------------------------------------------------------------
if(ROCKETSIM_BUILD_TESTS)
    add_executable(differential_harness
        tests/differential/harness_main.cpp
        tests/differential/cpu_ref_sim.cpp
        tests/differential/golden_master.cpp
        tests/differential/scenarios/scenario_registry.cpp
        tests/differential/scenarios/bounce_scenarios.cpp
        tests/differential/scenarios/car_scenarios.cpp
        tests/differential/scenarios/ablation_scenarios.cpp
        tests/differential/scenarios/arena_scenarios.cpp
        tests/differential/scenarios/multicar_scenarios.cpp
        tests/differential/scenarios/random_scenarios.cpp
    )

    target_include_directories(differential_harness PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/differential
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/differential/scenarios
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/libsrc/bullet3-3.24
    )

    target_link_libraries(differential_harness PRIVATE
        rocketsim_cpu
        rocketsim_cuda_core
    )

    add_executable(test_math tests/unit/test_math.cu)
    target_include_directories(test_math PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_math PRIVATE rocketsim_cuda_core)

    add_executable(test_soa tests/unit/test_soa.cu)
    target_include_directories(test_soa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_soa PRIVATE rocketsim_cuda_core)

    add_executable(test_sdf tests/unit/test_sdf.cu)
    target_include_directories(test_sdf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_sdf PRIVATE rocketsim_cuda_core)

    add_executable(test_integrator tests/unit/test_integrator.cu)
    target_include_directories(test_integrator PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_integrator PRIVATE rocketsim_cuda_core)

    add_executable(throughput_benchmark benchmarks/throughput_benchmark.cu)
    target_include_directories(throughput_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(throughput_benchmark PRIVATE rocketsim_cuda_core)

    add_executable(cpu_readme_benchmark benchmarks/cpu_readme_benchmark.cpp)
    target_include_directories(cpu_readme_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/libsrc/bullet3-3.24
    )
    target_link_libraries(cpu_readme_benchmark PRIVATE rocketsim_cpu)

    add_executable(unified_soccar_benchmark
        benchmarks/unified_soccar_benchmark.cu
        tests/differential/cpu_ref_sim.cpp
    )
    target_include_directories(unified_soccar_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/differential
        ${CMAKE_CURRENT_SOURCE_DIR}/libsrc/bullet3-3.24
    )
    target_link_libraries(unified_soccar_benchmark PRIVATE
        rocketsim_cpu
        rocketsim_cuda_core
    )

    # CTest Integration
    enable_testing()
    add_test(NAME TestMath COMMAND test_math)
    add_test(NAME TestSoA COMMAND test_soa)
    add_test(NAME TestSdf COMMAND test_sdf)
    add_test(NAME TestIntegrator COMMAND test_integrator)
    add_test(NAME TestPythonBindings COMMAND "${Python_EXECUTABLE}" -m pytest "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_bindings.py" -v)
    add_test(NAME DifferentialHarness COMMAND differential_harness --ticks 60 --envs 4 --report --check "${CMAKE_CURRENT_SOURCE_DIR}/docs/parity_thresholds.json")
endif()