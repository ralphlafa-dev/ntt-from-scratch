cmake_minimum_required(VERSION 3.14)
project(NTT-playground LANGUAGES C CXX)

# ── C library ──────────────────────────────────────────────
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(ntt STATIC
    src/mod_arith.c
    src/ntt.c
    src/ntt_nega.c
    src/ntt_nega_ifma.c
)
target_include_directories(ntt PUBLIC src)
target_compile_options(ntt PRIVATE -Wall -Wextra -O2)

# ── Demo executable ───────────────────────────────────────
add_executable(ntt_demo src/main.c)
target_link_libraries(ntt_demo PRIVATE ntt)
target_compile_options(ntt_demo PRIVATE -Wall -Wextra -O2)

# ── Tests (C++ / Google Test) ─────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()
find_package(GTest REQUIRED)

add_executable(test_ntt tests/test_ntt.cpp tests/test_ntt_nega.cpp)
target_link_libraries(test_ntt PRIVATE ntt GTest::gtest_main)
target_compile_options(test_ntt PRIVATE -Wall -Wextra -O2)

include(GoogleTest)
gtest_discover_tests(test_ntt)
