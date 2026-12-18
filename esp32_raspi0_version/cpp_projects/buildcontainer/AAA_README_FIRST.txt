This build container can be built with the following command:
podman build . --tag your_tag_name

The built dev container can be run like this:
podman run --rm -it --net=host --volume /home/didi/workspace:/workspace your_tag_name /bin/bash

Notice that the poky.....sh yocto sdk package must be around to build this container

