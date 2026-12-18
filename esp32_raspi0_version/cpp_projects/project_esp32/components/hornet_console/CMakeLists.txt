idf_component_register(
    SRCS "console.cpp"
    INCLUDE_DIRS "include"
    REQUIRES esp_common driver vfs
    PRIV_REQUIRES console
)
