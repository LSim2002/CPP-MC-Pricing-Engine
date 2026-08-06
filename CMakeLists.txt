#CMakeLists.txt is not code. It's the build recipe. The .hpp files are just text sitting on disk  
#CMake is what tells the compiler they exist, where to find them, which C++ standard to use, and what 
#executable to produce. 




cmake_minimum_required(VERSION 3.20)
project(mc_pricing_engine LANGUAGES CXX)
#Names the project, says it's C++ (not C or Fortran).


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Compile as C++20 (needed for concepts later, and std::numbers



# 'mc' is an INTERFACE library: a header-only target meaning It compiles nothing itself;
# it just says "anyone who links me gets include/ on their include path".
add_library(mc INTERFACE)
target_include_directories(mc INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
#This is the line that connects CMakeLists.txt to code like normal_cdf.hpp. It says: anyone who 
#links mc gets include/ added to their include search path. That's why #include 
#"mc/math/normal_cdf.hpp" resolves — the compiler starts at include/, then walks mc/math/normal_cdf.hpp.

#hpp is header plus plus. 
#What a header is: a file meant to be #included into other files. Not compiled on its own, 
#just textually pasted in wherever it's included. Only .cpp files get compiled.
#Which is why your CMakeLists.txt lists tests/test_math.cpp but never mentions normal_cdf.hpp — 
#the .hpp gets swallowed into the .cpp by the #include before the compiler even starts.


if(MSVC)
    target_compile_options(mc INTERFACE /W4)
else()
    target_compile_options(mc INTERFACE -Wall -Wextra)
endif()
#Turn on warnings. The flags differ between Microsoft's 
#compiler and GCC/Clang, hence the if. Keeps the project buildable on Linux later.





# FetchContent downloads Catch2's source from GitHub and builds it as part of
# this project. 
include(FetchContent)
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.5.2
)
FetchContent_MakeAvailable(Catch2)

add_executable(tests
    tests/test_math.cpp
    tests/test_welford.cpp
    tests/test_black_scholes.cpp
    tests/test_engine.cpp
    tests/test_asian.cpp
    tests/test_variance_reduction.cpp
    tests/test_sobol.cpp
    tests/test_barrier.cpp
    tests/test_basket.cpp
    tests/test_greeks.cpp
)
#Declares actual programs to produce, compiled from these .cpp. 
#Note only .cpp files are ever listed here; headers are never listed, because they're not
#compiled, they're pasted in by #include.



target_link_libraries(tests PRIVATE mc Catch2::Catch2WithMain)
#tests.exe needs two things: your mc target (which hands it the include/ path, so #include "mc/math/..." works) 
#and Catch2 (which supplies TEST_CASE, CHECK_THAT, and the main() function you never wrote).

#The chain, in one sentence: test_math.cpp says #include "mc/math/normal_cdf.hpp" → 
#it can only find that file because tests links mc → and mc carries the instruction "look in include/".




add_executable(convergence_european src/convergence_european.cpp)
target_link_libraries(convergence_european PRIVATE mc)


add_executable(variance_reduction_table src/variance_reduction_table.cpp)
target_link_libraries(variance_reduction_table PRIVATE mc)


add_executable(qmc_experiments src/qmc_experiments.cpp)
target_link_libraries(qmc_experiments PRIVATE mc)

add_executable(barrier_bias src/barrier_bias.cpp)
target_link_libraries(barrier_bias PRIVATE mc)

add_executable(greeks_comparison src/greeks_comparison.cpp)
target_link_libraries(greeks_comparison PRIVATE mc)
