cmake_minimum_required(VERSION 3.16)
project(Demosaicking)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP
find_package(OpenMP REQUIRED)

# Add the SDL3 include path
include_directories(${CMAKE_SOURCE_DIR}/libs/SDL3/include)

# Add the directory containing SDL3.lib for linker
link_directories(${CMAKE_SOURCE_DIR}/libs/SDL3/lib/x64)

# Create executable from your source file
add_executable(Demosaicking Demosaicking.cpp)

# Compiler optimizations
target_compile_options(Demosaicking PRIVATE -O3 -march=native -ffast-math)

# Link against SDL3 and OpenMP
target_link_libraries(Demosaicking PRIVATE SDL3 OpenMP::OpenMP_CXX)

# Copy SDL3.dll after build
add_custom_command(TARGET Demosaicking POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/libs/SDL3/lib/x64/SDL3.dll
        $<TARGET_FILE_DIR:Demosaicking>)
