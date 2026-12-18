#dh projectname
project(hornet_yolo)

file(GLOB hornet_yolo_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

include_directories(
	.
	../version
	../common
)

add_executable(hornet_yolo ${hornet_yolo_SRC})
target_link_libraries(hornet_yolo common version ${BOOST_LIBRARIES} ${OPENCV_LIBRARIES} ${TENSORFLOWLITE_LIBRARIES} ${ABSEIL_LIBRARIES} ${OS_SPECIFIC_LIBRARIES})
