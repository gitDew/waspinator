idf_component_register(
    SRCS "inference.cc"
    INCLUDE_DIRS "include"
    REQUIRES esp_common esp_timer model
)

# TFLite Micro is added via idf_component.yml
