#!/usr/bin/env bash

if [[ "" == "$BUILDCONTAINER" ]]; then

  echo "ERROR: You must call this script from inside the buildcontainer!"
  exit 1;

fi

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

mkdir -p target/build 2>/dev/null
pushd target/build

cmake -DCROSSCOMPILE_SYSTEM=YES -DCMAKE_TOOLCHAIN_FILE=../../cmake/TARGETtoolchain.cmake ../..
cmake --build . -j
/opt/sdk/sysroots/x86_64-pokysdk-linux/usr/bin/aarch64-poky-linux/aarch64-poky-linux-strip --strip-all ../bin/hornet_yolo
/opt/sdk/sysroots/x86_64-pokysdk-linux/usr/bin/aarch64-poky-linux/aarch64-poky-linux-strip --strip-all ../bin/hornet_mnetv2
/opt/sdk/sysroots/x86_64-pokysdk-linux/usr/bin/aarch64-poky-linux/aarch64-poky-linux-strip --strip-all ../bin/capture

ERR=$?
exit $ERR
