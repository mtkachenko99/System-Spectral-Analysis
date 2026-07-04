cmake_minimum_required(VERSION 3.20)
project(ssa_cpp VERSION 2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/CompilerOptions.cmake)

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
file(GLOB_RECURSE SSA_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)

add_library(ssa STATIC ${SSA_SOURCES})
target_include_directories(ssa PUBLIC ${CMAKE_SOURCE_DIR}/include)
ssa_set_warnings(ssa)

# ---------------------------------------------------------------------------
# CLI application
# ---------------------------------------------------------------------------
add_executable(ssa-cli apps/ssa-cli/main.cpp)
target_include_directories(ssa-cli PRIVATE ${CMAKE_SOURCE_DIR}/apps/ssa-cli)
target_link_libraries(ssa-cli PRIVATE ssa)
ssa_set_warnings(ssa-cli)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
