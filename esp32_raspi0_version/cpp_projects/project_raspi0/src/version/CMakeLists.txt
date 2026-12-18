#dh projectname
project(version)

file(GLOB version_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
)

add_library(version ${version_SRC})
