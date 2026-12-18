#!/usr/bin/env bash

#dh check boost
if [ ! -e ../boost/boost/any.hpp ]; then
./build_boost.sh
fi

#dh check opencv
if [ ! -e ../opencv/include/opencv4/opencv2/opencv.hpp ]; then
./build_opencv.sh
fi

#dh check flatbuffers
if [ ! -e ../flatbuffers/include/flatbuffers/flatbuffers.h ]; then
./build_flatbuffers.sh
fi

#dh check tensorflow lite
if [ ! -e ../tensorflowlite/include/tensorflow/lite/interpreter.h ]; then
./build_tensorflowlite.sh
fi

