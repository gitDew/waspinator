#!/usr/bin/env bash

mkdir build 2>/dev/null
pushd build >/dev/null
cmake ..
make
ERR=$?
popd >/dev/null
exit $ERR
