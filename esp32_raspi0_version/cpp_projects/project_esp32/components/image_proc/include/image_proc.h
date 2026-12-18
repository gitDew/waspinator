/**
 * @file image_proc.h
 * @brief Image processing utilities for hornet detection
 * 
 * This module wraps esp_imgfx and provides additional utilities for:
 * - Color space conversion (RGB to Grayscale)
 */

#ifndef IMAGE_PROC_H
#define IMAGE_PROC_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize image processing module
 * 
 * @return ESP_OK on success
 */
esp_err_t image_proc_init(void);

/**
 * @brief Convert RGB565 image to grayscale
 * 
 * Converts RGB565 data in native byte order (e.g., from JPEG decoder) to grayscale.
 * Uses luminance formula: Y = 0.299*R + 0.587*G + 0.114*B
 * 
 * @param rgb565_src Source RGB565 image data (native byte order)
 * @param gray_dst Destination grayscale buffer
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t image_proc_rgb565_to_gray(const uint8_t *rgb565_src, uint8_t *gray_dst,
                                     int width, int height);

#ifdef __cplusplus
}
#endif

#endif // IMAGE_PROC_H
