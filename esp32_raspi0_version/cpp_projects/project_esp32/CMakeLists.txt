# Hornet ESP32 - Asian Hornet Detection System
# For ESP-IDF 5.1/5.2

cmake_minimum_required(VERSION 3.16)

# Include component directories
set(EXTRA_COMPONENT_DIRS 
    "${CMAKE_CURRENT_SOURCE_DIR}/components"
)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)

project(hornet_esp32)
