# Standalone project: HEXL forces global cache settings (build type, flags),
# so it is kept out of the main build.
cmake_minimum_required(VERSION 3.14)
project(NTT-bench LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Intel HEXL (pinned) ────────────────────────────────────
set(HEXL_BENCHMARK OFF CACHE BOOL "" FORCE)
set(HEXL_TESTING OFF CACHE BOOL "" FORCE)
# HEXL pulls in a 2021 cpu_features that CMake 4 rejects without this
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

include(FetchContent)
FetchContent_Declare(hexl
    GIT_REPOSITORY https://github.com/IntelLabs/hexl.git
    GIT_TAG        66940b64e94daffa1f25d4f3e2f96b1ea98ebdb6
)
FetchContent_MakeAvailable(hexl)

# ── Our library, same flags as the main build ──────────────
add_library(ntt STATIC ../src/mod_arith.c ../src/ntt.c ../src/ntt_nega.c ../src/ntt_nega_ifma.c)
target_include_directories(ntt PUBLIC ../src)
target_compile_options(ntt PRIVATE -Wall -Wextra -O2)

add_executable(bench_ntt bench_ntt.cpp)
target_link_libraries(bench_ntt PRIVATE ntt hexl)
target_compile_options(bench_ntt PRIVATE -Wall -Wextra -O2)
