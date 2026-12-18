/**
 * @file image_proc.cpp
 * @brief Image processing implementation (software-only)
 * 
 * Adapted from ESP32 version - uses software implementations only
 * (no esp_imgfx hardware acceleration).
 */

#include <cstdint>
#include <cstring>
#include <cstdlib>

#include "esp_log.h"
#include "image_proc.h"

static const char *TAG = "image_proc";

static bool s_initialized = false;

namespace {

/**
 * @brief Software RGB565 to grayscale conversion
 * 
 * RGB565 format: RRRRRGGGGGGBBBBB (16 bits)
 */
void rgb565_to_gray_sw(const uint8_t *rgb565_src, uint8_t *gray_dst, int width, int height)
{
    const uint16_t *src = reinterpret_cast<const uint16_t*>(rgb565_src);
    
    for (int i = 0; i < width * height; i++)
    {
        uint32_t pixel = src[i];

        //dh a simplified conversion algorithm that produces grayscale that enough OK for us
        gray_dst[i] = static_cast< uint8_t >( ( ( pixel % 2048 ) * 32 + pixel ) >> 9 );
    }
}

/**
 * @brief Software RGB888 to grayscale conversion
 */
void rgb888_to_gray_sw(const uint8_t *rgb_src, uint8_t *gray_dst, int width, int height)
{
    for (int i = 0; i < width * height; i++) {
        uint8_t r = rgb_src[i * 3];
        uint8_t g = rgb_src[i * 3 + 1];
        uint8_t b = rgb_src[i * 3 + 2];
        
        // Y = 0.299*R + 0.587*G + 0.114*B
        gray_dst[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
    }
}

/**
 * @brief Software ROI extraction for grayscale images
 */
void extract_roi_gray_sw(const uint8_t *src, int src_width, [[maybe_unused]] int src_height,
                          int start_x, int start_y, int roi_size, uint8_t *dst)
{
    for (int y = 0; y < roi_size; y++) {
        const uint8_t *src_row = &src[(start_y + y) * src_width + start_x];
        uint8_t *dst_row = &dst[y * roi_size];
        std::memcpy(dst_row, src_row, roi_size);
    }
}

/**
 * @brief Software ROI extraction for RGB888 images
 */
void extract_roi_rgb_sw(const uint8_t *src, int src_width, [[maybe_unused]] int src_height,
                         int start_x, int start_y, int roi_size, uint8_t *dst)
{
    for (int y = 0; y < roi_size; y++) {
        const uint8_t *src_row = &src[((start_y + y) * src_width + start_x) * 3];
        uint8_t *dst_row = &dst[y * roi_size * 3];
        std::memcpy(dst_row, src_row, roi_size * 3);
    }
}

/**
 * @brief Software ROI extraction for RGB565 images
 */
void extract_roi_rgb565_sw(const uint8_t *src, int src_width, [[maybe_unused]] int src_height,
                            int start_x, int start_y, int roi_size, uint8_t *dst)
{
    for (int y = 0; y < roi_size; y++) {
        const uint8_t *src_row = &src[((start_y + y) * src_width + start_x) * 2];
        uint8_t *dst_row = &dst[y * roi_size * 2];
        std::memcpy(dst_row, src_row, roi_size * 2);
    }
}

} // anonymous namespace

extern "C" {

esp_err_t image_proc_init()
{
    s_initialized = true;
    ESP_LOGI(TAG, "Image processing initialized (software mode)");
    return ESP_OK;
}

esp_err_t image_proc_rgb_to_gray(const uint8_t *rgb_src, uint8_t *gray_dst,
                                  int width, int height)
{
    if (rgb_src == nullptr || gray_dst == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    rgb888_to_gray_sw(rgb_src, gray_dst, width, height);
    return ESP_OK;
}

esp_err_t image_proc_rgb565_to_gray(const uint8_t *rgb565_src, uint8_t *gray_dst,
                                     int width, int height)
{
    if (rgb565_src == nullptr || gray_dst == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    rgb565_to_gray_sw(rgb565_src, gray_dst, width, height);
    return ESP_OK;
}

esp_err_t image_proc_extract_roi_gray(const uint8_t *src, int src_width, int src_height,
                                       int center_x, int center_y, int roi_size,
                                       uint8_t *dst)
{
    if (src == nullptr || dst == nullptr || roi_size <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    int half_size = roi_size / 2;
    
    // Calculate ROI bounds, clamping to image boundaries
    int start_x = center_x - half_size;
    int start_y = center_y - half_size;
    
    // Clamp to valid range
    if (start_x < 0) start_x = 0;
    if (start_y < 0) start_y = 0;
    if (start_x + roi_size > src_width) start_x = src_width - roi_size;
    if (start_y + roi_size > src_height) start_y = src_height - roi_size;
    
    // Final boundary check
    if (start_x < 0 || start_y < 0) {
        ESP_LOGE(TAG, "ROI size (%d) larger than image (%dx%d)", 
                 roi_size, src_width, src_height);
        return ESP_ERR_INVALID_SIZE;
    }

    extract_roi_gray_sw(src, src_width, src_height, start_x, start_y, roi_size, dst);
    return ESP_OK;
}

esp_err_t image_proc_extract_roi_rgb(const uint8_t *src, int src_width, int src_height,
                                      int center_x, int center_y, int roi_size,
                                      uint8_t *dst)
{
    if (src == nullptr || dst == nullptr || roi_size <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    int half_size = roi_size / 2;
    
    // Calculate ROI bounds, clamping to image boundaries
    int start_x = center_x - half_size;
    int start_y = center_y - half_size;
    
    // Clamp to valid range
    if (start_x < 0) start_x = 0;
    if (start_y < 0) start_y = 0;
    if (start_x + roi_size > src_width) start_x = src_width - roi_size;
    if (start_y + roi_size > src_height) start_y = src_height - roi_size;
    
    // Final boundary check
    if (start_x < 0 || start_y < 0) {
        ESP_LOGE(TAG, "ROI size (%d) larger than image (%dx%d)", 
                 roi_size, src_width, src_height);
        return ESP_ERR_INVALID_SIZE;
    }

    extract_roi_rgb_sw(src, src_width, src_height, start_x, start_y, roi_size, dst);
    return ESP_OK;
}

esp_err_t image_proc_extract_roi_rgb565(const uint8_t *src, int src_width, int src_height,
                                         int center_x, int center_y, int roi_size,
                                         uint8_t *dst)
{
    if (src == nullptr || dst == nullptr || roi_size <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    int half_size = roi_size / 2;
    
    // Calculate ROI bounds, clamping to image boundaries
    int start_x = center_x - half_size;
    int start_y = center_y - half_size;
    
    // Clamp to valid range
    if (start_x < 0) start_x = 0;
    if (start_y < 0) start_y = 0;
    if (start_x + roi_size > src_width) start_x = src_width - roi_size;
    if (start_y + roi_size > src_height) start_y = src_height - roi_size;
    
    // Final boundary check
    if (start_x < 0 || start_y < 0) {
        ESP_LOGE(TAG, "ROI size (%d) larger than image (%dx%d)", 
                 roi_size, src_width, src_height);
        return ESP_ERR_INVALID_SIZE;
    }

    extract_roi_rgb565_sw(src, src_width, src_height, start_x, start_y, roi_size, dst);
    return ESP_OK;
}

esp_err_t image_proc_scale_gray(const uint8_t *src, int src_width, int src_height,
                                 uint8_t *dst, int dst_width, int dst_height)
{
    if (src == nullptr || dst == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Simple nearest-neighbor scaling for grayscale
    for (int y = 0; y < dst_height; y++) {
        int src_y = (y * src_height) / dst_height;
        for (int x = 0; x < dst_width; x++) {
            int src_x = (x * src_width) / dst_width;
            dst[y * dst_width + x] = src[src_y * src_width + src_x];
        }
    }
    return ESP_OK;
}

esp_err_t image_proc_scale_rgb(const uint8_t *src, int src_width, int src_height,
                                uint8_t *dst, int dst_width, int dst_height)
{
    if (src == nullptr || dst == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Nearest-neighbor software scaling
    for (int y = 0; y < dst_height; y++) {
        int src_y = (y * src_height) / dst_height;
        for (int x = 0; x < dst_width; x++) {
            int src_x = (x * src_width) / dst_width;
            int src_idx = (src_y * src_width + src_x) * 3;
            int dst_idx = (y * dst_width + x) * 3;
            dst[dst_idx] = src[src_idx];
            dst[dst_idx + 1] = src[src_idx + 1];
            dst[dst_idx + 2] = src[src_idx + 2];
        }
    }
    return ESP_OK;
}

esp_err_t image_proc_crop_center_square(const uint8_t *src, int src_width, int src_height,
                                         int bytes_per_pixel, uint8_t *dst, int *dst_size)
{
    if (src == nullptr || dst == nullptr || dst_size == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Determine square size (minimum of width and height)
    int size = (src_width < src_height) ? src_width : src_height;
    *dst_size = size;

    // Calculate starting offsets for center crop
    int start_x = (src_width - size) / 2;
    int start_y = (src_height - size) / 2;

    if (bytes_per_pixel == 1) {
        extract_roi_gray_sw(src, src_width, src_height, start_x, start_y, size, dst);
    } else if (bytes_per_pixel == 2) {
        extract_roi_rgb565_sw(src, src_width, src_height, start_x, start_y, size, dst);
    } else if (bytes_per_pixel == 3) {
        extract_roi_rgb_sw(src, src_width, src_height, start_x, start_y, size, dst);
    } else {
        ESP_LOGE(TAG, "Unsupported bytes per pixel: %d", bytes_per_pixel);
        return ESP_ERR_NOT_SUPPORTED;
    }

    return ESP_OK;
}

void image_proc_deinit()
{
    s_initialized = false;
    ESP_LOGI(TAG, "Image processing deinitialized");
}

} // extern "C"
