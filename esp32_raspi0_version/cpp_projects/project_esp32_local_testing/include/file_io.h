/**
 * @file file_io.h
 * @brief File I/O for local testing (adapted from ESP32 sdcard.h)
 * 
 * Provides the same BMP read/write interface as the ESP32 sdcard module
 * but uses standard filesystem operations for local testing.
 */

#ifndef FILE_IO_H
#define FILE_IO_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Check if file I/O is initialized
 * 
 * @return true if initialized
 */
bool file_io_is_initialized(void);

/**
 * @brief Get the base path for file operations
 * 
 * @return Base path string
 */
const char *file_io_get_base_path(void);

/**
 * @brief Write grayscale image as 8-bit BMP
 * 
 * Creates a proper 8-bit grayscale BMP with a 256-entry grayscale palette.
 * 
 * @param filename Filename (relative to base path, should end in .bmp)
 * @param gray_data Grayscale image data (1 byte per pixel)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t file_io_write_gray_bmp(const char *filename, const uint8_t *gray_data,
                                  int width, int height);

/**
 * @brief Write RGB888 image as 24-bit BMP
 * 
 * @param filename Filename (relative to base path, should end in .bmp)
 * @param rgb_data RGB888 image data (3 bytes per pixel)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t file_io_write_rgb_bmp(const char *filename, const uint8_t *rgb_data,
                                 int width, int height);

/**
 * @brief Write RGB565 image as 24-bit BMP
 * 
 * Converts RGB565 data to 24-bit BGR for BMP output.
 * 
 * @param filename Filename (relative to base path, should end in .bmp)
 * @param rgb565_data RGB565 image data (2 bytes per pixel, little-endian)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t file_io_write_rgb565_bmp(const char *filename, const uint8_t *rgb565_data,
                                    int width, int height);

/**
 * @brief Read grayscale 8-bit BMP
 * 
 * Reads an 8-bit grayscale BMP file into a buffer.
 * 
 * @param filename Filename (relative to base path, should end in .bmp)
 * @param gray_data Output buffer for grayscale data (must be pre-allocated)
 * @param expected_width Expected image width
 * @param expected_height Expected image height
 * @return ESP_OK on success, ESP_ERR_INVALID_SIZE if dimensions don't match
 */
esp_err_t file_io_read_gray_bmp(const char *filename, uint8_t *gray_data,
                                 int expected_width, int expected_height);

/**
 * @brief Read 24-bit RGB BMP into RGB565 buffer
 * 
 * Reads a 24-bit RGB BMP file and converts to RGB565 (little-endian).
 * RGB565 format: RRRRRGGGGGGBBBBB (16 bits per pixel)
 * 
 * @param filename Filename (relative to base path, should end in .bmp)
 * @param rgb565_data Output buffer for RGB565 data (must be pre-allocated, 2 bytes per pixel)
 * @param expected_width Expected image width
 * @param expected_height Expected image height
 * @return ESP_OK on success, ESP_ERR_INVALID_SIZE if dimensions don't match
 */
esp_err_t file_io_read_rgb565_bmp(const char *filename, uint8_t *rgb565_data,
                                   int expected_width, int expected_height);

/**
 * @brief Check if a file exists
 * 
 * @param filename Filename (relative to base path)
 * @return true if file exists, false otherwise
 */
bool file_io_file_exists(const char *filename);

#ifdef __cplusplus
}
#endif

#endif // FILE_IO_H
