# ---------------------------------------------------------------------------
# Lightweight built-in test target (no external framework required).
# ---------------------------------------------------------------------------
add_executable(ssa_tests test_main.cpp)
target_link_libraries(ssa_tests PRIVATE ssa)
ssa_set_warnings(ssa_tests)
add_test(NAME ssa_tests COMMAND ssa_tests)

# ---------------------------------------------------------------------------
# GoogleTest suite (fetched at configure time). Disable with -DSSA_USE_GTEST=OFF
# for fully offline builds.
# ---------------------------------------------------------------------------
option(SSA_USE_GTEST "Build the GoogleTest suite" ON)

if(SSA_USE_GTEST)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW ON
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(ssa_gtests gtest/test_filters.cpp gtest/test_synchrosqueeze.cpp)
    target_link_libraries(ssa_gtests PRIVATE ssa GTest::gtest_main)
    ssa_set_warnings(ssa_gtests)

    include(GoogleTest)
    gtest_discover_tests(ssa_gtests)
endif()
