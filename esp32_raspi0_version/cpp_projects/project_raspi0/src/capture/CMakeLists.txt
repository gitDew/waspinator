#dh projectname
project(capture)

file(GLOB capture_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
	../version
	../common
)

add_executable(capture ${capture_SRC})
target_link_libraries(capture common version ${BOOST_LIBRARIES} ${OPENCV_LIBRARIES} ${OS_SPECIFIC_LIBRARIES})

