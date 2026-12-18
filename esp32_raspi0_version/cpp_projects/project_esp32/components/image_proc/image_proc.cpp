/**
 * @file image_proc.cpp
 * @brief Image processing implementation using esp_imgfx
 * 
 * Uses Espressif's optimized esp_imgfx library for color conversion.
 * Falls back to software implementations for unsupported conversions.
 */

#include "image_proc.h"
#include <cstring>
#include <cstdlib>
#include "esp_log.h"
#include "esp_heap_caps.h"

// esp_imgfx headers
#include "esp_imgfx_color_convert.h"

static const char *TAG = "image_proc";

// Static handles for esp_imgfx operations
static esp_imgfx_color_convert_handle_t s_color_convert_handle = nullptr;

// Initialization flags
static bool s_initialized = false;

namespace {

/**
 * @brief Software RGB565 to grayscale conversion
 * 
 * The esp_imgfx library doesn't support RGB565->Y conversion,
 * so we implement it in software.
 * 
 * Expects RGB565 in native byte order (e.g., from JPEG decoder).
 */
void rgb565_to_gray_sw(const uint8_t *rgb565_src, uint8_t *gray_dst, int width, int height)
{
	const uint16_t *src = reinterpret_cast<const uint16_t*>(rgb565_src);

#if 0
    
    for (int i = 0; i < width * height; i++) {
        uint16_t pixel = src[i];
        
        // RGB565 in native byte order (no swap needed for JPEG decoded data)
        // RGB565 format: RRRRRGGGGGGBBBBB
        uint8_t r = ((pixel >> 11) & 0x1F) << 3;  // 5 bits -> 8 bits
        uint8_t g = ((pixel >> 5) & 0x3F) << 2;   // 6 bits -> 8 bits
        uint8_t b = (pixel & 0x1F) << 3;          // 5 bits -> 8 bits
        
        // Standard luminance formula: Y = 0.299*R + 0.587*G + 0.114*B
        // Using integer approximation: Y = (77*R + 150*G + 29*B) >> 8
        gray_dst[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
    }
#endif // 0

	for (int i = 0; i < width * height; ++i)
	{
	    uint32_t pixel = src[i];
	
	    //dh a simplified conversion algorithm that produces grayscale that enough OK for us
	    gray_dst[i] = static_cast< uint8_t >( ( ( pixel % 2048 ) * 32 + pixel ) >> 9 );
	 }
}

} // anonymous namespace

extern "C" {

esp_err_t image_proc_init()
{
    // Use pure software implementations for now.
    // The esp_imgfx library seems to have compatibility issues on ESP32 classic.
    // Our software implementations are fast enough for this use case.
    
    s_color_convert_handle = nullptr;
    
    s_initialized = true;
    ESP_LOGI(TAG, "Image processing initialized (software mode)");
    return ESP_OK;
}

esp_err_t image_proc_rgb565_to_gray(const uint8_t *rgb565_src, uint8_t *gray_dst,
                                     int width, int height)
{
    if (rgb565_src == nullptr || gray_dst == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Use software conversion (esp_imgfx doesn't support RGB565 -> Y)
    rgb565_to_gray_sw(rgb565_src, gray_dst, width, height);
    return ESP_OK;
}

} // extern "C"
