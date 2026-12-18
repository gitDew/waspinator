# File originally taken from: http://www.cmake.org/pipermail/cmake/2006-October/011446.html
#
# Find the FlatBuffers includes and library
#
# This module defines
# FLATBUFFERS_INCLUDE_DIR, where to find tiff.h, etc.
# FLATBUFFERS_LIBRARIES (unix only), the libraries to link against to use FlatBuffers.
# FLATBUFFERS_LIBRARY_DIR (windows only), the libraries to link against to use FlatBuffers.
# FLATBUFFERS_FOUND, If false, do not try to use FlatBuffers.
# FLATBUFFERS_STATIC, Set to true if the library is static
# FLATBUFFERS_DEFINES, the needed defines for the library

if(NOT CROSSCOMPILE_SYSTEM)

    set(FLATBUFFERS_FOUND "FALSE")

    FIND_PATH(FLATBUFFERS_INCLUDE_DIR flatbuffers/flatbuffers.h
      local/flatbuffers/include
      NO_CMAKE_SYSTEM_PATH
    )

    message( STATUS "Finding FlatBuffers..." )
    message( STATUS "FlatBuffers Include Dir: ${FLATBUFFERS_INCLUDE_DIR}" )

    # -- search for static libs --

    # boost program_options
    FIND_LIBRARY(FLATBUFFERS_LIBRARY_STATIC libflatbuffers.a ${FLATBUFFERS_INCLUDE_DIR}/../lib)

    IF(FLATBUFFERS_INCLUDE_DIR)
        IF(FLATBUFFERS_LIBRARY_STATIC)
          SET(FLATBUFFERS_FOUND "TRUE")
          SET(FLATBUFFERS_STATIC "TRUE")
          SET(FLATBUFFERS_LIBRARIES ${FLATBUFFERS_LIBRARY_STATIC})
          message( STATUS "FlatBuffers Libraries:   ${FLATBUFFERS_LIBRARIES}" )
          message( STATUS "FlatBuffers Static:      ${FLATBUFFERS_STATIC}" )
        ENDIF()
    ENDIF(FLATBUFFERS_INCLUDE_DIR)

    message( STATUS "FlatBuffers Defines:   ${FLATBUFFERS_DEFINES}" )
    
else()

    set(FLATBUFFERS_FOUND "FALSE")

    FIND_PATH(FLATBUFFERS_INCLUDE_DIR flatbuffers/flatbuffers.h
      /usr/include
    )

    message( STATUS "Finding FlatBuffers..." )
    message( STATUS "FlatBuffers Include Dir: ${FLATBUFFERS_INCLUDE_DIR}" )

    IF(FLATBUFFERS_INCLUDE_DIR)
      SET(FLATBUFFERS_FOUND "TRUE")
      SET(FLATBUFFERS_STATIC "TRUE")
      SET(FLATBUFFERS_LIBRARIES "")
      message( STATUS "FlatBuffers Static:      ${FLATBUFFERS_STATIC}" )
    ENDIF(FLATBUFFERS_INCLUDE_DIR)

    message( STATUS "FlatBuffers Defines:   ${FLATBUFFERS_DEFINES}" )

endif()
