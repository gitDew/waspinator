idf_component_register(
    SRCS "sdcard.cpp"
    INCLUDE_DIRS "include"
    REQUIRES esp_common fatfs driver sdmmc heap
)
