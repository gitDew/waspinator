/**
 * @file image_proc.h
 * @brief Image processing utilities for hornet detection
 * 
 * Adapted from ESP32 version - same interface, software-only implementation.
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
 * @brief Pixel format enumeration
 */
typedef enum {
    IMAGE_FMT_RGB565,       /**< RGB565 (2 bytes per pixel) */
    IMAGE_FMT_RGB888,       /**< RGB888 (3 bytes per pixel) */
    IMAGE_FMT_GRAYSCALE,    /**< Grayscale (1 byte per pixel) */
} image_format_t;

/**
 * @brief Image buffer structure
 */
typedef struct {
    uint8_t *data;          /**< Pointer to pixel data */
    int width;              /**< Image width */
    int height;             /**< Image height */
    image_format_t format;  /**< Pixel format */
} image_buffer_t;

/**
 * @brief Convert RGB888 image to grayscale
 * 
 * Uses luminance formula: Y = 0.299*R + 0.587*G + 0.114*B
 * 
 * @param rgb_src Source RGB888 image data
 * @param gray_dst Destination grayscale buffer (must be width*height bytes)
 * @param width Image width
 * @param height Image height
 * @return ESP_OK on success
 */
esp_err_t image_proc_rgb_to_gray(const uint8_t *rgb_src, uint8_t *gray_dst,
                                  int width, int height);

/**
 * @brief Convert RGB565 image to grayscale
 * 
 * Converts RGB565 data in native byte order to grayscale.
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

/**
 * @brief Extract a square ROI from a grayscale image
 * 
 * Extracts a region centered at (center_x, center_y) with the given size.
 * If the ROI would extend beyond image boundaries, it is clamped.
 * 
 * @param src Source grayscale image
 * @param src_width Source image width
 * @param src_height Source image height
 * @param center_x Center X coordinate for ROI
 * @param center_y Center Y coordinate for ROI
 * @param roi_size Size of square ROI to extract
 * @param dst Destination buffer (must be roi_size * roi_size bytes)
 * @return ESP_OK on success
 */
esp_err_t image_proc_extract_roi_gray(const uint8_t *src, int src_width, int src_height,
                                       int center_x, int center_y, int roi_size,
                                       uint8_t *dst);

/**
 * @brief Extract a square ROI from an RGB888 image
 * 
 * @param src Source RGB888 image
 * @param src_width Source image width
 * @param src_height Source image height
 * @param center_x Center X coordinate for ROI
 * @param center_y Center Y coordinate for ROI
 * @param roi_size Size of square ROI to extract
 * @param dst Destination buffer (must be roi_size * roi_size * 3 bytes)
 * @return ESP_OK on success
 */
esp_err_t image_proc_extract_roi_rgb(const uint8_t *src, int src_width, int src_height,
                                      int center_x, int center_y, int roi_size,
                                      uint8_t *dst);

/**
 * @brief Extract a square ROI from an RGB565 image
 * 
 * @param src Source RGB565 image (2 bytes per pixel, little-endian)
 * @param src_width Source image width
 * @param src_height Source image height
 * @param center_x Center X coordinate for ROI
 * @param center_y Center Y coordinate for ROI
 * @param roi_size Size of square ROI to extract
 * @param dst Destination buffer (must be roi_size * roi_size * 2 bytes)
 * @return ESP_OK on success
 */
esp_err_t image_proc_extract_roi_rgb565(const uint8_t *src, int src_width, int src_height,
                                         int center_x, int center_y, int roi_size,
                                         uint8_t *dst);

/**
 * @brief Scale a grayscale image using nearest-neighbor
 * 
 * @param src Source image
 * @param src_width Source width
 * @param src_height Source height
 * @param dst Destination buffer
 * @param dst_width Destination width
 * @param dst_height Destination height
 * @return ESP_OK on success
 */
esp_err_t image_proc_scale_gray(const uint8_t *src, int src_width, int src_height,
                                 uint8_t *dst, int dst_width, int dst_height);

/**
 * @brief Scale an RGB888 image using nearest-neighbor
 * 
 * @param src Source image
 * @param src_width Source width
 * @param src_height Source height
 * @param dst Destination buffer
 * @param dst_width Destination width
 * @param dst_height Destination height
 * @return ESP_OK on success
 */
esp_err_t image_proc_scale_rgb(const uint8_t *src, int src_width, int src_height,
                                uint8_t *dst, int dst_width, int dst_height);

/**
 * @brief Crop center of image to square
 * 
 * @param src Source image data
 * @param src_width Source width
 * @param src_height Source height
 * @param bytes_per_pixel Bytes per pixel (1 for gray, 3 for RGB888)
 * @param dst Destination buffer
 * @param dst_size Output square size (min of width, height)
 * @return ESP_OK on success
 */
esp_err_t image_proc_crop_center_square(const uint8_t *src, int src_width, int src_height,
                                         int bytes_per_pixel, uint8_t *dst, int *dst_size);


#ifdef __cplusplus
}
#endif

#endif // IMAGE_PROC_H
