#!/usr/bin/env bash

# define the project
PROJECT=opencv

# figure out where the script resides
BASEDIR=$(dirname $0)

# move there (+ -> 1)
pushd $BASEDIR

# remember base dir
BASE_DIRECTORY=$(dirname `pwd`)

# remove a possibly existing directory
rm -rf $BASE_DIRECTORY/$PROJECT
rm -rf $BASE_DIRECTORY/$PROJECT.tmp
rm -rf $BASE_DIRECTORY/$PROJECT.build

# extract package
pushd $BASE_DIRECTORY
tar xfv ../contrib/opencv-4.13.0.tar.gz
mv opencv-4.13.0 ${PROJECT}.tmp
popd

# a build dir
mkdir $BASE_DIRECTORY/$PROJECT.build

# switch to subdir (+ -> 2)
pushd $BASE_DIRECTORY/$PROJECT.build

cmake -DCMAKE_INSTALL_PREFIX=../$PROJECT -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILDopenv_apps=OFF -DWITH_PNG=ON -DWITH_JPEG=ON -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITHOPENJPEG=OFF -DWITH_JASPER=OFF -DWITHOPENEXR=OFF -DWITH_PROTOBUF=OFF -DBUILD_PROTOBUF=OFF -DWITH_IPP=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_calib3d=OFF -DBUILD_opencv_java_bindings_generator=OFF -DBUILD_opencv_js_bindings_generator=OFF -DBUILD_opencv_ml=OFF -DBUILD_opencv_objc_bindings_generator=OFF -DBUILD_opencv_python_bindings_generator=OFF -DBUILD_opencv_python_tests=OFF -DOPENCV_FFMPEG_ENABLE_LIBAVDEVICE=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF ../${PROJECT}.tmp

#dh build
cmake --build . -j

#dh install
cmake --install .

# move back in directory stack
popd

#dh clean up unneeded dirs
rm -rf $BASE_DIRECTORY/$PROJECT.tmp
rm -rf $BASE_DIRECTORY/$PROJECT.build

popd


