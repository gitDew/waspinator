#dh projectname
project(camctl)

file(GLOB camctl_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
	../version
)

add_executable(camctl ${camctl_SRC})
target_link_libraries(camctl version ncurses ${OS_SPECIFIC_LIBRARIES})

