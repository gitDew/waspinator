cmake_minimum_required( VERSION 3.10 )

# ==== Begin of set build type ====

# set(buildtype "Release")
set(buildtype "Debug")

SET(CMAKE_BUILD_TYPE ${buildtype} CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG   "${CMAKE_CXX_FLAGS_DEBUG}   -Wall -ggdb -fvisibility=hidden -std=c++17 -fPIC -fno-omit-frame-pointer ${CROSS_INCLUDES} ${CROSS_SYSROOT}" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Wall -O2 -fvisibility=hidden -std=c++17 -fPIC ${CROSS_INCLUDES} ${CROSS_SYSROOT}" CACHE STRING "" FORCE)
set(CMAKE_EXE_LINKER_FLAGS     "${CMAKE_EXE_LINKER_FLAGS}     ${CROSS_SYSROOT} -Wl,--copy-dt-needed-entries" CACHE STRING "" FORCE)
set(CMAKE_SHARED_LINKER_FLAGS  "${CMAKE_SHARED_LINKER_FLAGS}  ${CROSS_SYSROOT} -Wl,--copy-dt-needed-entries" CACHE STRING "" FORCE)
set(CMAKE_MODULE_LINKER_FLAGS  "${CMAKE_MODULE_LINKER_FLAGS}  ${CROSS_SYSROOT} -Wl,--copy-dt-needed-entries" CACHE STRING "" FORCE)

SET (CMAKE_CONFIGURATION_TYPES "${buildtype}" CACHE STRING "" FORCE)
MARK_AS_ADVANCED(CMAKE_CONFIGURATION_TYPES)
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# ==== End of set build type ====

SET(LIBRARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/../lib)
SET(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/../bin)

#dh projectname
project(hornet)
#set ( CMAKE_VERBOSE_MAKEFILE TRUE )

# ==== Beginn of library evaluation ====

find_package(Boost REQUIRED)
find_package(Opencv REQUIRED)
find_package(TensorFlowLite REQUIRED)
find_package(FlatBuffers REQUIRED)

# ==== End of library evaluation ====

# ==== Begin of os specific needed libraries ====

#dh this is not completely correct. Non-Linux systems do not need rt
set (OS_SPECIFIC_LIBRARIES rt pthread)

# ==== End of os specific needed libraries ======

#dh the definitions
add_definitions(
	${BOOST_DEFINES}	
	${OPENCV_DEFINES}	
	${TENSORFLOWLITE_DEFINES}	
	${FLATBUFFERS_DEFINES}	
)

if(CROSSCOMPILE_SYSTEM)
	add_definitions(-DCROSSCOMPILE_SYSTEM)
endif()

include_directories(
	${BOOST_INCLUDE_DIR} 
	${OPENCV_INCLUDE_DIR} 
	${TENSORFLOWLITE_INCLUDE_DIR} 
	${FLATBUFFERS_INCLUDE_DIR} 
)

link_directories(
	${BOOST_LIBRARY_DIR}
	${OPENCV_LIBRARY_DIR}
	${TENSORFLOWLITE_LIBRARY_DIR}
	${FLATBUFFERS_LIBRARY_DIR}
)

add_subdirectory(src)
