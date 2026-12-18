# File originally taken from: http://www.cmake.org/pipermail/cmake/2006-October/011446.html
#
# Find the Boost includes and library
#
# This module defines
# BOOST_INCLUDE_DIR, where to find tiff.h, etc.
# BOOST_LIBRARIES (unix only), the libraries to link against to use Boost.
# BOOST_LIBRARY_DIR (windows only), the libraries to link against to use Boost.
# BOOST_FOUND, If false, do not try to use Boost.
# BOOST_STATIC, Set to true if the library is static
# BOOST_DEFINES, the needed defines for the library

if(NOT CROSSCOMPILE_SYSTEM)

    set(BOOST_FOUND "FALSE")

    FIND_PATH(BOOST_INCLUDE_DIR boost/any.hpp
        local/boost
        NO_CMAKE_SYSTEM_PATH
    )

    message( STATUS "Finding Boost..." )
    message( STATUS "Boost Include Dir: ${BOOST_INCLUDE_DIR}" )

    # -- search for static libs --

    # boost program_options
    FIND_LIBRARY(BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC libboost_program_options.a ${BOOST_INCLUDE_DIR}/stage/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # boost test
    FIND_LIBRARY(BOOST_LIBRARY_TEST_STATIC libboost_unit_test_framework.a ${BOOST_INCLUDE_DIR}/stage/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # -- search for shared libs --

    # boost program_options
    FIND_LIBRARY(BOOST_LIBRARY_PROGRAM_OPTIONS_SHARED libboost_program_options.so ${BOOST_INCLUDE_DIR}/stage/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # boost test
    FIND_LIBRARY(BOOST_LIBRARY_TEST_SHARED libboost_unit_test_framework.so ${BOOST_INCLUDE_DIR}/stage/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    IF(BOOST_INCLUDE_DIR)
        IF(BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC AND BOOST_LIBRARY_TEST_STATIC)
            SET(BOOST_FOUND "TRUE")
            SET(BOOST_STATIC "TRUE")
            SET(BOOST_LIBRARIES ${BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC})
            SET(BOOST_TEST_LIBRARIES ${BOOST_LIBRARY_TEST_STATIC})
            message( STATUS "Boost Libraries:   ${BOOST_LIBRARIES}" )
            message( STATUS "Boost Test Libraries:   ${BOOST_TEST_LIBRARIES}" )
            message( STATUS "Boost Static:      ${BOOST_STATIC}" )
        ENDIF()
    ENDIF(BOOST_INCLUDE_DIR)

    message( STATUS "Boost Defines:   ${BOOST_DEFINES}" )

else()

    set(BOOST_FOUND "FALSE")

    FIND_PATH(BOOST_INCLUDE_DIR boost/any.hpp
        /usr/include
    )

    message( STATUS "Finding Boost..." )
    message( STATUS "Boost Include Dir: ${BOOST_INCLUDE_DIR}" )

    # -- search for static libs --

    # boost program_options
    FIND_LIBRARY(BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC libboost_program_options.a /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # boost test
    FIND_LIBRARY(BOOST_LIBRARY_TEST_STATIC libboost_unit_test_framework.a /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # -- search for shared libs --

    # boost program_options
    # FIND_LIBRARY(BOOST_LIBRARY_PROGRAM_OPTIONS_SHARED libboost_program_options.so /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    # boost test
    # FIND_LIBRARY(BOOST_LIBRARY_TEST_SHARED libboost_unit_test_framework.so /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)

    IF(BOOST_INCLUDE_DIR)
        IF(BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC AND BOOST_LIBRARY_TEST_STATIC)
            SET(BOOST_FOUND "TRUE")
            SET(BOOST_STATIC "TRUE")
            SET(BOOST_LIBRARIES ${BOOST_LIBRARY_PROGRAM_OPTIONS_STATIC})
            SET(BOOST_TEST_LIBRARIES ${BOOST_LIBRARY_TEST_STATIC})
            message( STATUS "Boost Libraries:   ${BOOST_LIBRARIES}" )
            message( STATUS "Boost Test Libraries:   ${BOOST_TEST_LIBRARIES}" )
            message( STATUS "Boost Static:      ${BOOST_STATIC}" )
        ENDIF()
    ENDIF(BOOST_INCLUDE_DIR)

    message( STATUS "Boost Defines:   ${BOOST_DEFINES}" )

endif()
