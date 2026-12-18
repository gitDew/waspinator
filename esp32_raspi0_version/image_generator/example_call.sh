#!/bin/bash

python3 generate_insect_images.py --backgrounds images_background/ --insects images_velutina_train --rounds 10 --output output_velutina_train
python3 generate_insect_images.py --backgrounds images_background/ --insects images_velutina_test --rounds 10 --output output_velutina_test
python3 generate_insect_images.py --backgrounds images_background/ --insects images_velutina_val --rounds 10 --output output_velutina_val
python3 generate_insect_images.py --backgrounds images_background/ --insects images_other_train --rounds 10 --output output_other_train
python3 generate_insect_images.py --backgrounds images_background/ --insects images_other_test --rounds 10 --output output_other_test
python3 generate_insect_images.py --backgrounds images_background/ --insects images_other_val --rounds 10 --output output_other_val

