# Lightweight test targets (no external framework required).
add_executable(ssa_tests test_main.cpp)
target_link_libraries(ssa_tests PRIVATE ssa)
ssa_set_warnings(ssa_tests)
add_test(NAME ssa_tests COMMAND ssa_tests)
