cmake_minimum_required(VERSION 3.14)
project(hornet_local_testing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler warnings
add_compile_options(-O0 -ggdb -Wall -Wextra -Wpedantic)

# Source files
set(SOURCES
    src/main.cpp
    src/file_io.cpp
    src/image_proc.cpp
    src/blobdetect.cpp
    src/inference.cpp
    src/consts.cpp
    src/timing.cpp
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Output directory
set_target_properties(${PROJECT_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Print build info
message(STATUS "Building ${PROJECT_NAME}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
