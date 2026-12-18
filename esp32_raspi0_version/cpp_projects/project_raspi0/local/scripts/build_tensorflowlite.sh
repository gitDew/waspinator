#!/usr/bin/env bash

# define the project
PROJECT=tensorflowlite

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
tar xfv ../contrib/tensorflow-2.19.1.tar.gz
mv tensorflow-2.19.1 ${PROJECT}.tmp
popd

# a build dir
mkdir $BASE_DIRECTORY/$PROJECT.build

#dh prepare needed subdirs for installation
mkdir $BASE_DIRECTORY/$PROJECT
mkdir $BASE_DIRECTORY/$PROJECT/lib

# switch to subdir (+ -> 2)
pushd $BASE_DIRECTORY/$PROJECT.build

#start build
cmake ../${PROJECT}.tmp/tensorflow/lite -DBUILD_SHARED_LIBS=ON

#dh build
cmake --build . -j

#dh installation is complete bullshit in the cmake script. So do this by hand
cp libxnnpack-delegate.a ../tensorflowlite/lib/
find . -name '*.so' -exec cp {} ../tensorflowlite/lib \;
pushd ../${PROJECT}.tmp/tensorflow
find . -name '*.h' | egrep -v '^\./python' > ../../__LIST
popd
pushd ..
cat __LIST | while read i; do mkdir -p `dirname tensorflowlite/include/tensorflow/$i`; cp tensorflowlite.tmp/tensorflow/$i tensorflowlite/include/tensorflow/$i; done
rm -f __LIST
popd

# move back in directory stack
popd

#dh clean up unneeded dirs
rm -rf $BASE_DIRECTORY/$PROJECT.tmp
rm -rf $BASE_DIRECTORY/$PROJECT.build

popd

rm -rf $PROJECT.build

