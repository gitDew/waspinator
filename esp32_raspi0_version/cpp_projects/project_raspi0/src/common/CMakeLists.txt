#dh projectname
project(common)

file(GLOB common_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
)

add_library(common ${common_SRC})
