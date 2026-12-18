#!/usr/bin/env bash

# define the project
PROJECT=boost

# figure out where the script resides
BASEDIR=$(dirname $0)

# move there (+ -> 1)
pushd $BASEDIR

# remember base dir
BASE_DIRECTORY=$(dirname `pwd`)

# remove a possibly existing directory
rm -rf $BASE_DIRECTORY/$PROJECT

# extract package
pushd $BASE_DIRECTORY
tar xfv ../contrib/boost_1_85_0.tar.bz2
mv boost_1_85_0 boost
popd

# return to here (- -> 1)
popd

# switch to subdir (+ -> 2)
pushd $BASE_DIRECTORY/$PROJECT

# execute the bootstrap script
./bootstrap.sh

# run bjam
./b2 cxxflags=-fPIC --with-test --with-program_options threading=multi link=static runtime-link=shared

# move back in directory stack
popd
popd
