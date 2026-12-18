#!/usr/bin/env bash

# define the project
PROJECT=flatbuffers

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
tar xfv ../contrib/flatbuffers-24.3.25.tar.gz
mv flatbuffers-24.3.25 ${PROJECT}.tmp
popd

# a build dir
mkdir $BASE_DIRECTORY/$PROJECT.build

# switch to subdir (+ -> 2)
pushd $BASE_DIRECTORY/$PROJECT.build

cmake -DCMAKE_INSTALL_PREFIX=../$PROJECT ../${PROJECT}.tmp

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
