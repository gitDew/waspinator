#!/usr/bin/env bash

pushd local/scripts
./build_all.sh
popd

GITVERSION=`git rev-list HEAD --count`
BASEVERSION=`cat hornet.version | xargs`
VERSION="${BASEVERSION}.$GITVERSION"

pushd src/version
cat version.cpp.in | sed -r "s/VERSION/$VERSION/g" > version.tmp
if [ ! -e version.cpp ]; then
  mv version.tmp version.cpp
else
  if [ "" != "`diff -q version.tmp version.cpp`" ]; then
    mv version.tmp version.cpp
  else
    rm version.tmp
  fi
fi
popd

mkdir -p host/build 2>/dev/null
pushd host/build
cmake ../..
cmake --build . -j
popd

ERR=$?
exit $ERR
