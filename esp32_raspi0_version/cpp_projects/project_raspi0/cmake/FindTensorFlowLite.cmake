# File originally taken from: http://www.cmake.org/pipermail/cmake/2006-October/011446.html
#
# Find the TensorFlowLite includes and library
#
# This module defines
# TENSORFLOWLITE_INCLUDE_DIR, where to find tiff.h, etc.
# TENSORFLOWLITE_LIBRARIES (unix only), the libraries to link against to use TensorFlowLite.
# TENSORFLOWLITE_LIBRARY_DIR (windows only), the libraries to link against to use TensorFlowLite.
# TENSORFLOWLITE_FOUND, If false, do not try to use TensorFlowLite.
# TENSORFLOWLITE_STATIC, Set to true if the library is static
# TENSORFLOWLITE_DEFINES, the needed defines for the library

if(NOT CROSSCOMPILE_SYSTEM)

    set(TENSORFLOWLITE_FOUND "FALSE")

    FIND_PATH(TENSORFLOWLITE_INCLUDE_DIR tensorflow/lite/interpreter.h
      local/tensorflowlite/include
      NO_CMAKE_SYSTEM_PATH
    )

    message( STATUS "Finding TensorFlowLite..." )
    message( STATUS "TensorFlowLite Include Dir: ${TENSORFLOWLITE_INCLUDE_DIR}" )

    # -- search for libs --

    # tflite
    FIND_LIBRARY(TENSORFLOWLITE_LIBRARY_SHARED libtensorflow-lite.so ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # xnnpack-delegate
    FIND_LIBRARY(TENSORFLOWLITE_XNNPACK_DELEGATE_LIBRARY_STATIC libxnnpack-delegate.a ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # logging
    FIND_LIBRARY(ABSEIL_LIBRARY_LOG_INTERNAL_MESSAGE_SHARED libabsl_log_internal_message.so ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # logging
    FIND_LIBRARY(ABSEIL_LIBRARY_LOG_INTERNAL_NULLGUARD_SHARED libabsl_log_internal_nullguard.so ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    IF(TENSORFLOWLITE_INCLUDE_DIR)
	    IF(TENSORFLOWLITE_LIBRARY_SHARED AND TENSORFLOWLITE_XNNPACK_DELEGATE_LIBRARY_STATIC AND ABSEIL_LIBRARY_LOG_INTERNAL_MESSAGE_SHARED AND ABSEIL_LIBRARY_LOG_INTERNAL_NULLGUARD_SHARED)
          SET(TENSORFLOWLITE_FOUND "TRUE")
          SET(TENSORFLOWLITE_STATIC "TRUE")
          SET(TENSORFLOWLITE_LIBRARIES ${TENSORFLOWLITE_LIBRARY_SHARED} ${TENSORFLOWLITE_XNNPACK_DELEGATE_LIBRARY_STATIC} ${ABSEIL_LIBRARY_LOG_INTERNAL_MESSAGE_SHARED} ${ABSEIL_LIBRARY_LOG_INTERNAL_NULLGUARD_SHARED})
          message( STATUS "TensorFlowLite Libraries:   ${TENSORFLOWLITE_LIBRARIES}" )
          message( STATUS "TensorFlowLite Static:      ${TENSORFLOWLITE_STATIC}" )
        ENDIF()
    ENDIF(TENSORFLOWLITE_INCLUDE_DIR)

    message( STATUS "TensorFlowLite Defines:   ${TENSORFLOWLITE_DEFINES}" )
    
else()

    set(TENSORFLOWLITE_FOUND "FALSE")

    FIND_PATH(TENSORFLOWLITE_INCLUDE_DIR tensorflow/lite/interpreter.h
      /usr/include
    )

    message( STATUS "Finding TensorFlowLite..." )
    message( STATUS "TensorFlowLite Include Dir: ${TENSORFLOWLITE_INCLUDE_DIR}" )

    # -- search for libs --

    # tflite
    FIND_LIBRARY(TENSORFLOWLITE_LIBRARY_STATIC libtensorflow2-lite.a ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # xnnpack-delegate
#    FIND_LIBRARY(TENSORFLOWLITE_XNNPACK_DELEGATE_LIBRARY_STATIC libxnnpack-delegate.a ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # logging
#    FIND_LIBRARY(ABSEIL_LIBRARY_LOG_INTERNAL_MESSAGE_SHARED libabsl_log_internal_message.so ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    # logging
#    FIND_LIBRARY(ABSEIL_LIBRARY_LOG_INTERNAL_NULLGUARD_SHARED libabsl_log_internal_nullguard.so ${TENSORFLOWLITE_INCLUDE_DIR}/../lib)

    IF(TENSORFLOWLITE_INCLUDE_DIR)
	    IF(TENSORFLOWLITE_LIBRARY_STATIC)
          SET(TENSORFLOWLITE_FOUND "TRUE")
          SET(TENSORFLOWLITE_STATIC "TRUE")
          SET(TENSORFLOWLITE_LIBRARIES ${TENSORFLOWLITE_LIBRARY_STATIC})
          message( STATUS "TensorFlowLite Libraries:   ${TENSORFLOWLITE_LIBRARIES}" )
          message( STATUS "TensorFlowLite Static:      ${TENSORFLOWLITE_STATIC}" )
        ENDIF()
    ENDIF(TENSORFLOWLITE_INCLUDE_DIR)

    message( STATUS "TensorFlowLite Defines:   ${TENSORFLOWLITE_DEFINES}" )
    
endif ()    
