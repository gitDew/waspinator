#!/bin/bash

BASEDIR=$(pwd | sed -r 's!erni/asian_hornet_projects/cpp/project_raspi0!!g')

podman run --rm -it --net=host --volume $BASEDIR:/workspace buildcontainer_v7 /bin/bash
