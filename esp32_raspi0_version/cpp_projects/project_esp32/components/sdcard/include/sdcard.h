/**
 * @file sdcard.h
 * @brief SD card support for hornet detection system
 * 
 * Supports both SDMMC (1-bit) and SPI modes, selected at compile time.
 */

#ifndef SDCARD_H
#define SDCARD_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize SD card
 * 
 * Mode (SDMMC or SPI) is selected via Kconfig at compile time.
 * 
 * @return ESP_OK on success
 */
esp_err_t sdcard_init(void);

/**
 * @brief Check if SD card is mounted
 * 
 * @return true if card is mounted and ready
 */
bool sdcard_is_mounted(void);

/**
 * @brief Get SD card mount point
 * 
 * @return Mount point path (e.g., "/sdcard")
 */
const char *sdcard_get_mount_point(void);

/**
 * @brief Write a JPEG image to SD card
 * 
 * @param filename Filename (without path, e.g., "image_001.jpg")
 * @param data JPEG data buffer
 * @param size Size of JPEG data in bytes
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_jpeg(const char *filename, const uint8_t *data, size_t size);

/**
 * @brief Write text to a file
 * 
 * @param filename Filename (without path)
 * @param text Text content
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_text(const char *filename, const char *text);

/**
 * @brief Write RGB888 image as BMP to SD card
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param rgb_data RGB888 image data
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_rgb_bmp(const char *filename, const uint8_t *rgb_data,
                                int width, int height);

/**
 * @brief Write a cropped region of an RGB565 image as BMP to SD card
 * 
 * This function writes directly from the camera buffer without needing
 * a large intermediate RGB888 buffer. Converts RGB565 to RGB888 during write.
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param rgb565_data RGB565 image data (full frame)
 * @param src_width Source image width
 * @param src_height Source image height
 * @param crop_x X offset for crop region
 * @param crop_y Y offset for crop region
 * @param crop_width Width of crop region
 * @param crop_height Height of crop region
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_rgb565_bmp_cropped(const char *filename, 
                                           const uint8_t *rgb565_data,
                                           int src_width, int src_height,
                                           int crop_x, int crop_y,
                                           int crop_width, int crop_height);

/**
 * @brief Write grayscale image as 8-bit BMP to SD card
 * 
 * Creates a proper 8-bit grayscale BMP with a 256-entry grayscale palette.
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param gray_data Grayscale image data (1 byte per pixel)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_gray_bmp(const char *filename, const uint8_t *gray_data,
                                 int width, int height);

/**
 * @brief Read grayscale 8-bit BMP from SD card
 * 
 * Reads an 8-bit grayscale BMP file into a buffer.
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param gray_data Output buffer for grayscale data (must be pre-allocated)
 * @param expected_width Expected image width
 * @param expected_height Expected image height
 * @return ESP_OK on success, ESP_ERR_INVALID_SIZE if dimensions don't match
 */
esp_err_t sdcard_read_gray_bmp(const char *filename, uint8_t *gray_data,
                                int expected_width, int expected_height);

/**
 * @brief Read 24-bit RGB BMP from SD card into RGB565 buffer
 * 
 * Reads a 24-bit RGB BMP file and converts to RGB565 format.
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param rgb565_data Output buffer for RGB565 data (must be pre-allocated, 2 bytes per pixel)
 * @param expected_width Expected image width
 * @param expected_height Expected image height
 * @return ESP_OK on success, ESP_ERR_INVALID_SIZE if dimensions don't match
 */
esp_err_t sdcard_read_rgb_bmp(const char *filename, uint8_t *rgb565_data,
                               int expected_width, int expected_height);

/**
 * @brief Check if a file exists on SD card
 * 
 * @param filename Filename (without path)
 * @return true if file exists, false otherwise
 */
bool sdcard_file_exists(const char *filename);

/**
 * @brief Write RGB565 image as 24-bit BMP to SD card
 * 
 * Converts RGB565 to RGB888 during write. Handles byte order from JPEG decoder.
 * 
 * @param filename Filename (without path, should end in .bmp)
 * @param rgb565_data RGB565 image data (2 bytes per pixel)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t sdcard_write_rgb565_bmp(const char *filename, const uint8_t *rgb565_data,
                                   int width, int height);

/**
 * @brief Get free space on SD card
 * 
 * @param total_kb Total capacity in KB (output)
 * @param free_kb Free space in KB (output)
 * @return ESP_OK on success
 */
esp_err_t sdcard_get_space(uint32_t *total_kb, uint32_t *free_kb);

/**
 * @brief Unmount and deinitialize SD card
 */
void sdcard_deinit(void);

#ifdef __cplusplus
}
#endif

#endif // SDCARD_H
