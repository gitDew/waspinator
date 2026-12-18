idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES 
        blob_detect
        inference
        image_proc
        hornet_console
        sdcard
        esp_timer
        driver
        espressif__esp32-camera
)
