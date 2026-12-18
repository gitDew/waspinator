# File originally taken from: http://www.cmake.org/pipermail/cmake/2006-October/011446.html
#
# Find the OpenCV includes and library
#
# This module defines
# OPENCV_INCLUDE_DIR, where to find tiff.h, etc.
# OPENCV_LIBRARIES (unix only), the libraries to link against to use OpenCV.
# OPENCV_LIBRARY_DIR (windows only), the libraries to link against to use OpenCV.
# OPENCV_FOUND, If false, do not try to use OpenCV.
# OPENCV_SHARED, Set to true if the library is static
# OPENCV_DEFINES, the needed defines for the library

if(NOT CROSSCOMPILE_SYSTEM)

    set(OPENCV_FOUND "FALSE")

    FIND_PATH(OPENCV_INCLUDE_DIR opencv2/opencv.hpp
      local/opencv/include/opencv4
      NO_CMAKE_SYSTEM_PATH
    )

    message( STATUS "Finding OpenCV..." )
    message( STATUS "OpenCV Include Dir: ${OPENCV_INCLUDE_DIR}" )

    # -- search for static libs --

    # core
    FIND_LIBRARY(OPENCV_LIBRARY_CORE_SHARED libopencv_core.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # video
    FIND_LIBRARY(OPENCV_LIBRARY_VIDEO_SHARED libopencv_video.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # videoio
    FIND_LIBRARY(OPENCV_LIBRARY_VIDEOIO_SHARED libopencv_videoio.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # imgproc
    FIND_LIBRARY(OPENCV_LIBRARY_IMGPROC_SHARED libopencv_imgproc.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # imgcodecs
    FIND_LIBRARY(OPENCV_LIBRARY_IMGCODECS_SHARED libopencv_imgcodecs.so ${OPENCV_INCLUDE_DIR}/../../lib)

    IF(OPENCV_INCLUDE_DIR)
        IF(OPENCV_LIBRARY_CORE_SHARED AND OPENCV_LIBRARY_VIDEO_SHARED AND OPENCV_LIBRARY_VIDEOIO_SHARED AND OPENCV_LIBRARY_IMGCODECS_SHARED AND OPENCV_LIBRARY_IMGPROC_SHARED)
          SET(OPENCV_FOUND "TRUE")
          SET(OPENCV_SHARED "TRUE")
          SET(OPENCV_LIBRARIES ${OPENCV_LIBRARY_CORE_SHARED} ${OPENCV_LIBRARY_IMGPROC_SHARED} ${OPENCV_LIBRARY_IMGCODECS_SHARED} ${OPENCV_LIBRARY_VIDEO_SHARED} ${OPENCV_LIBRARY_VIDEOIO_SHARED})
          message( STATUS "OpenCV Libraries:   ${OPENCV_LIBRARIES}" )
          message( STATUS "OpenCV Static:      ${OPENCV_SHARED}" )
        ENDIF()
    ENDIF(OPENCV_INCLUDE_DIR)

    message( STATUS "OpenCV Defines:   ${OPENCV_DEFINES}" )

else()

    set(OPENCV_FOUND "FALSE")

    FIND_PATH(OPENCV_INCLUDE_DIR opencv2/opencv.hpp
      /usr/include/opencv4
    )

    message( STATUS "Finding OpenCV..." )
    message( STATUS "OpenCV Include Dir: ${OPENCV_INCLUDE_DIR}" )

    # -- search for static libs --

    # core
    FIND_LIBRARY(OPENCV_LIBRARY_CORE_SHARED libopencv_core.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # video
    FIND_LIBRARY(OPENCV_LIBRARY_VIDEO_SHARED libopencv_video.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # videoio
    FIND_LIBRARY(OPENCV_LIBRARY_VIDEOIO_SHARED libopencv_videoio.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # imgproc
    FIND_LIBRARY(OPENCV_LIBRARY_IMGPROC_SHARED libopencv_imgproc.so ${OPENCV_INCLUDE_DIR}/../../lib)

    # imgcodecs
    FIND_LIBRARY(OPENCV_LIBRARY_IMGCODECS_SHARED libopencv_imgcodecs.so ${OPENCV_INCLUDE_DIR}/../../lib)

    IF(OPENCV_INCLUDE_DIR)
        IF(OPENCV_LIBRARY_CORE_SHARED AND OPENCV_LIBRARY_VIDEO_SHARED AND OPENCV_LIBRARY_VIDEOIO_SHARED AND OPENCV_LIBRARY_IMGCODECS_SHARED AND OPENCV_LIBRARY_IMGPROC_SHARED)
          SET(OPENCV_FOUND "TRUE")
          SET(OPENCV_SHARED "TRUE")
          SET(OPENCV_LIBRARIES ${OPENCV_LIBRARY_CORE_SHARED} ${OPENCV_LIBRARY_IMGPROC_SHARED} ${OPENCV_LIBRARY_IMGCODECS_SHARED} ${OPENCV_LIBRARY_VIDEO_SHARED} ${OPENCV_LIBRARY_VIDEOIO_SHARED})
          message( STATUS "OpenCV Libraries:   ${OPENCV_LIBRARIES}" )
          message( STATUS "OpenCV Static:      ${OPENCV_SHARED}" )
        ENDIF()
    ENDIF(OPENCV_INCLUDE_DIR)

    message( STATUS "OpenCV Defines:   ${OPENCV_DEFINES}" )

endif()
