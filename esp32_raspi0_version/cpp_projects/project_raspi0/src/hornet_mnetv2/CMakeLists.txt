#dh projectname
project(hornet_mnetv2)

file(GLOB hornet_mnetv2_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
	../version
	../common
)

add_executable(hornet_mnetv2 ${hornet_mnetv2_SRC})
target_link_libraries(hornet_mnetv2 common version ${BOOST_LIBRARIES} ${OPENCV_LIBRARIES} ${TENSORFLOWLITE_LIBRARIES} ${ABSEIL_LIBRARIES} ${OS_SPECIFIC_LIBRARIES})

