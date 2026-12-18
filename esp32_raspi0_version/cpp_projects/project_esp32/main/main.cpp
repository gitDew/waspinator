/**
 * @file main.cpp
 * @brief Main application for Hornet ESP32 Detection System
 * 
 * This application detects Asian hornets (Vespa velutina) using a camera
 * and TensorFlow Lite Micro inference on an ESP32-CAM module.
 * 
 * Features:
 * - Serial console for commands
 * - SD card image storage (BMP format)
 * - Camera capture and TFLite inference
 */

#include <cstdio>
#include <cstring>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_log.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "esp_camera.h"
#include "img_converters.h"  // For JPEG decode (jpg2rgb565)
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "sdkconfig.h"

// Component headers
#include "blobdetect.h"
#include "image_proc.h"
#include "inference.h"
#include "sdcard.h"
#include "console.h"

static const char *TAG = "hornet_main";
static const char *SYSTEM_VERSION = "v0.0.118";

// Console UART configuration
#ifndef CONFIG_HORNET_CONSOLE_UART_NUM
#define CONFIG_HORNET_CONSOLE_UART_NUM 0
#endif

// Image sizes
#ifndef CONFIG_HORNET_DIFF_THRESHOLD
#define CONFIG_HORNET_DIFF_THRESHOLD 30
#endif

#ifndef CONFIG_HORNET_MIN_BLOB_PIXELS
#define CONFIG_HORNET_MIN_BLOB_PIXELS 100
#endif

#ifndef CONFIG_HORNET_GPIO_OUTPUT_PIN
#define CONFIG_HORNET_GPIO_OUTPUT_PIN 4
#endif

#ifndef CONFIG_HORNET_GPIO_OUTPUT_ACTIVE_MS
#define CONFIG_HORNET_GPIO_OUTPUT_ACTIVE_MS 1000
#endif

// Enable saving of debug images to SD card during inference
// Comment out or set to 0 to disable all debug image saving for production
#ifndef CONFIG_HORNET_SAVE_DEBUG_IMAGES
//#define CONFIG_HORNET_SAVE_DEBUG_IMAGES 1
#endif

// Inference input size
constexpr int INFERENCE_SIZE = 128;

// Use 600x600 for processing
constexpr int CROPPED_SIZE = 600;

// Enable this to draw bounding box and centroid markers on debug images
//#define SHOW_OBJECTS	1

// Working buffers
// 800x600 decoded from JPEG (SVGA direct), RGB565 (2 bytes/pixel)
static uint8_t *s_decoded_rgb565 = nullptr;

// 600x600 center crop, RGB565 (2 bytes/pixel)
static uint8_t *s_cropped_rgb565 = nullptr;

// --- Image dimensions ---
// SVGA resolution captured directly (no scaling)
static const int decoded_width  = 800;
static const int decoded_height = 600;
static const int crop_width     = 600;
static const int crop_height    = 600;

// the blob detection
static BlobDetect cBlobDetector;

// =============================================================================
// Debug visualization functions for object detection
// =============================================================================

#ifdef SHOW_OBJECTS

/**
 * @brief Draw a horizontal line on a grayscale image
 * 
 * @param img Grayscale image buffer
 * @param width Image width
 * @param height Image height
 * @param x1 Start X coordinate
 * @param x2 End X coordinate
 * @param y Y coordinate
 * @param color Pixel value (0=black, 255=white)
 */
static void draw_hline_gray(uint8_t *img, int width, int height, 
                            int x1, int x2, int y, uint8_t color)
{
    if (y < 0 || y >= height) return;
    if (x1 > x2) { int tmp = x1; x1 = x2; x2 = tmp; }
    if (x1 < 0) x1 = 0;
    if (x2 >= width) x2 = width - 1;
    
    for (int x = x1; x <= x2; x++) {
        img[y * width + x] = color;
    }
}

/**
 * @brief Draw a vertical line on a grayscale image
 * 
 * @param img Grayscale image buffer
 * @param width Image width
 * @param height Image height
 * @param x X coordinate
 * @param y1 Start Y coordinate
 * @param y2 End Y coordinate
 * @param color Pixel value (0=black, 255=white)
 */
static void draw_vline_gray(uint8_t *img, int width, int height,
                            int x, int y1, int y2, uint8_t color)
{
    if (x < 0 || x >= width) return;
    if (y1 > y2) { int tmp = y1; y1 = y2; y2 = tmp; }
    if (y1 < 0) y1 = 0;
    if (y2 >= height) y2 = height - 1;
    
    for (int y = y1; y <= y2; y++) {
        img[y * width + x] = color;
    }
}

/**
 * @brief Draw a filled rectangle on a grayscale image
 * 
 * @param img Grayscale image buffer
 * @param width Image width
 * @param height Image height
 * @param x Top-left X coordinate
 * @param y Top-left Y coordinate
 * @param w Rectangle width
 * @param h Rectangle height
 * @param color Pixel value (0=black, 255=white)
 */
static void draw_filled_rect_gray(uint8_t *img, int width, int height,
                                   int x, int y, int w, int h, uint8_t color)
{
    for (int dy = 0; dy < h; dy++) {
        int py = y + dy;
        if (py < 0 || py >= height) continue;
        for (int dx = 0; dx < w; dx++) {
            int px = x + dx;
            if (px < 0 || px >= width) continue;
            img[py * width + px] = color;
        }
    }
}

/**
 * @brief Draw bounding box with corner markers and centroid cross on grayscale image
 * 
 * Draws:
 * - White rectangle outline (1 pixel width)
 * - White 4x4 filled squares at each corner
 * - Black 8x8 cross (+) at centroid (1 pixel width)
 * 
 * @param img Grayscale image buffer
 * @param width Image width
 * @param height Image height
 * @param bbox_x Bounding box top-left X
 * @param bbox_y Bounding box top-left Y
 * @param bbox_w Bounding box width
 * @param bbox_h Bounding box height
 * @param centroid_x Centroid X coordinate
 * @param centroid_y Centroid Y coordinate
 */
static void draw_detection_markers_gray(uint8_t *img, int width, int height,
                                         int bbox_x, int bbox_y, int bbox_w, int bbox_h,
                                         int centroid_x, int centroid_y)
{
    const uint8_t WHITE = 255;
    const uint8_t BLACK = 0;
    const int CORNER_SIZE = 4;
    const int CROSS_SIZE = 8;  // Total size (extends 4 pixels each direction from center)
    
    // Calculate bounding box corners
    int x1 = bbox_x;
    int y1 = bbox_y;
    int x2 = bbox_x + bbox_w - 1;
    int y2 = bbox_y + bbox_h - 1;
    
    // Draw white rectangle outline (1 pixel width)
    draw_hline_gray(img, width, height, x1, x2, y1, WHITE);  // Top
    draw_hline_gray(img, width, height, x1, x2, y2, WHITE);  // Bottom
    draw_vline_gray(img, width, height, x1, y1, y2, WHITE);  // Left
    draw_vline_gray(img, width, height, x2, y1, y2, WHITE);  // Right
    
    // Draw 4x4 white filled corners
    draw_filled_rect_gray(img, width, height, x1, y1, CORNER_SIZE, CORNER_SIZE, WHITE);  // Top-left
    draw_filled_rect_gray(img, width, height, x2 - CORNER_SIZE + 1, y1, CORNER_SIZE, CORNER_SIZE, WHITE);  // Top-right
    draw_filled_rect_gray(img, width, height, x1, y2 - CORNER_SIZE + 1, CORNER_SIZE, CORNER_SIZE, WHITE);  // Bottom-left
    draw_filled_rect_gray(img, width, height, x2 - CORNER_SIZE + 1, y2 - CORNER_SIZE + 1, CORNER_SIZE, CORNER_SIZE, WHITE);  // Bottom-right
    
    // Draw black cross at centroid (8x8, + shape, 1 pixel width)
    int half_cross = CROSS_SIZE / 2;
    draw_hline_gray(img, width, height, centroid_x - half_cross, centroid_x + half_cross, centroid_y, BLACK);  // Horizontal
    draw_vline_gray(img, width, height, centroid_x, centroid_y - half_cross, centroid_y + half_cross, BLACK);  // Vertical
    
    ESP_LOGI(TAG, "Drew markers: bbox=(%d,%d,%d,%d), centroid=(%d,%d)", 
             bbox_x, bbox_y, bbox_w, bbox_h, centroid_x, centroid_y);
}

#endif // SHOW_OBJECTS

// =============================================================================


/**
 * @brief Fast center crop of RGB565 800x600 to 600x600
 * Copies the center 600x600 region from src to dst.
 * src_w, src_h = 800,600. crop_w, crop_h = 600,600.
 */
static void crop_center_rgb565_800_600_to_600_600(const uint8_t *src, uint8_t *dst)
{
    constexpr int SRC_W = 800;
    constexpr int CROP_W = 600;
    constexpr int CROP_H = 600;
    constexpr int BYTES_PER_PIXEL = 2;
    int x_offset = (SRC_W - CROP_W) / 2;  // 100
    for (int y = 0; y < CROP_H; ++y)
    {
        const uint8_t *src_row = src + ((y * SRC_W) + x_offset) * BYTES_PER_PIXEL;
        uint8_t *dst_row = dst + (y * CROP_W) * BYTES_PER_PIXEL;
        std::memcpy(dst_row, src_row, CROP_W * BYTES_PER_PIXEL);
    }
}

/**
 * @brief Decode JPEG frame buffer to RGB565 without scaling
 * 
 * Uses the esp32-camera's jpg2rgb565() function to decode JPEG data.
 * SVGA (800x600) is decoded directly without scaling.
 * The decoded image is placed in s_decoded_rgb565 buffer.
 * 
 * @param fb Camera frame buffer containing JPEG data
 * @return ESP_OK on success, ESP_FAIL on decode error
 */
static esp_err_t decode_jpeg_to_rgb565(camera_fb_t *fb)
{
    if (fb == nullptr || fb->format != PIXFORMAT_JPEG) {
        ESP_LOGE(TAG, "Invalid frame buffer or not JPEG format");
        return ESP_ERR_INVALID_ARG;
    }
    
    ESP_LOGI(TAG, "Decoding JPEG: %zu bytes, %dx%d (no scaling)", 
             fb->len, fb->width, fb->height);
    
    // jpg2rgb565 decodes JPEG to RGB565 format
    // JPG_SCALE_NONE = no scaling: SVGA 800x600 -> 800x600
    bool success = jpg2rgb565(fb->buf, fb->len, s_decoded_rgb565, JPG_SCALE_NONE);
    
    if (!success) {
        ESP_LOGE(TAG, "JPEG decode failed");
        return ESP_FAIL;
    }
    
    ESP_LOGI(TAG, "JPEG decode successful: %dx%d RGB565", fb->width, fb->height);
    return ESP_OK;
}

static uint8_t *s_current_gray = nullptr;
// 128x128x3 RGB inference ROI
static uint8_t *s_roi_rgb = nullptr;
static bool s_reference_captured = false;
static uint32_t s_image_counter = 0;
static uint32_t s_capture_counter = 0;

// Reference image filename
static const char *REFERENCE_FILENAME = "reference.bmp";

/**
 * @brief Result of a single inference cycle
 */
typedef struct {
    bool blob_detected;         /**< True if a blob was detected */
    bool velutina_detected;     /**< True if inference classified as velutina */
    int error_code;             /**< 0 on success, non-zero on error */
} inference_cycle_result_t;

// Forward declarations for console callbacks
static int perform_single_inference(void);
static inference_cycle_result_t perform_single_inference_ex(void);
static int perform_single_capture(void);
static int perform_reference_capture(void);
static int perform_auto_inference(void);

/**
 * @brief Create camera configuration for ESP32-CAM AI-Thinker
 */
static camera_config_t create_camera_config()
{
    camera_config_t config{};
    
    config.pin_pwdn = CONFIG_HORNET_CAMERA_PIN_PWDN;
    config.pin_reset = CONFIG_HORNET_CAMERA_PIN_RESET;
    config.pin_xclk = CONFIG_HORNET_CAMERA_PIN_XCLK;
    config.pin_sccb_sda = CONFIG_HORNET_CAMERA_PIN_SIOD;
    config.pin_sccb_scl = CONFIG_HORNET_CAMERA_PIN_SIOC;
    config.pin_d7 = CONFIG_HORNET_CAMERA_PIN_D7;
    config.pin_d6 = CONFIG_HORNET_CAMERA_PIN_D6;
    config.pin_d5 = CONFIG_HORNET_CAMERA_PIN_D5;
    config.pin_d4 = CONFIG_HORNET_CAMERA_PIN_D4;
    config.pin_d3 = CONFIG_HORNET_CAMERA_PIN_D3;
    config.pin_d2 = CONFIG_HORNET_CAMERA_PIN_D2;
    config.pin_d1 = CONFIG_HORNET_CAMERA_PIN_D1;
    config.pin_d0 = CONFIG_HORNET_CAMERA_PIN_D0;
    config.pin_vsync = CONFIG_HORNET_CAMERA_PIN_VSYNC;
    config.pin_href = CONFIG_HORNET_CAMERA_PIN_HREF;
    config.pin_pclk = CONFIG_HORNET_CAMERA_PIN_PCLK;
    
    // Use 8MHz XCLK to reduce visual artifacts (esp32-cam-webserver recommendation)
    config.xclk_freq_hz = 8000000;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;
    
    config.pixel_format = PIXFORMAT_JPEG;  // JPEG for better quality via OV2640 ISP pipeline
    config.frame_size = FRAMESIZE_SVGA;   // 800x600 - direct capture, no scaling needed

    config.jpeg_quality = 10;  // High quality (0-63, lower = better)
    config.fb_count = 2;  // Double buffer required for CAMERA_GRAB_LATEST to work correctly
    config.grab_mode = CAMERA_GRAB_LATEST;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    
    return config;
}

void configure_camera(sensor_t* s)
{
		// --- JPEG mode at SVGA resolution ---
		// Capture directly at 800x600 without scaling for wider field of view.
		// This makes objects appear smaller in the frame.
		s->set_pixformat(s, PIXFORMAT_JPEG);
		s->set_framesize(s, FRAMESIZE_SVGA);  // 800x600 direct
		
		// --- Image quality adjustments ---
		// Increase saturation for more vivid colors (range: -2 to +2)
		s->set_saturation(s, 2);  // Max saturation
		
		// Optional: slight contrast boost (range: -2 to +2)
		s->set_contrast(s, 1);
		
		// Optional: slight brightness adjustment (range: -2 to +2)
		// s->set_brightness(s, 0);  // Keep default
		
		ESP_LOGI(TAG, "Camera configured: SVGA JPEG (800x600), saturation=+2, contrast=+1");
}


/**
 * @brief Initialize the camera
 */
static esp_err_t camera_init()
{
    ESP_LOGI(TAG, "Initializing camera...");
    
    camera_config_t camera_config = create_camera_config();
    
    // Initialize the camera
    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera init failed: %s", esp_err_to_name(err));
        return err;
    }

    // Get sensor and adjust settings
    sensor_t *s = esp_camera_sensor_get();
    if (s != nullptr) 
	{
		configure_camera(s);	
		ESP_LOGI(TAG, "Camera initialized successfully");
    }
	else
	{
		ESP_LOGE(TAG, "Camera init failed: %s", esp_err_to_name(err));		
	}

    return ESP_OK;
}

/**
 * @brief Allocate working buffers
 * 
 * Buffers are sized for the cropped square image (600x600)
 */
static esp_err_t allocate_buffers()
{
    // Buffer sizes for JPEG decode pipeline:
    // - Camera captures SVGA 800x600 JPEG directly (no scaling)
    // - Decode to 800x600 RGB565
    // - Crop center 600x600 for processing
    constexpr int DECODED_WIDTH = 800;
    constexpr int DECODED_HEIGHT = 600;
    constexpr int CROPPED_WIDTH = 600;
    constexpr int CROPPED_HEIGHT = 600;
    constexpr int PIXEL_SIZE_RGB565 = 2; // 2 bytes per pixel
    
    int decoded_rgb565_size = DECODED_WIDTH * DECODED_HEIGHT * PIXEL_SIZE_RGB565;  // 960KB
    int cropped_rgb565_size = CROPPED_WIDTH * CROPPED_HEIGHT * PIXEL_SIZE_RGB565;  // 720KB
    int gray_size = CROPPED_WIDTH * CROPPED_HEIGHT;  // 360KB each
    int roi_rgb_size = INFERENCE_SIZE * INFERENCE_SIZE * 3;  // 49KB

    ESP_LOGI(TAG, "Allocating buffers: decoded_rgb565=%d, cropped_rgb565=%d, gray=%d x2, roi_rgb=%d",
             decoded_rgb565_size, cropped_rgb565_size, gray_size, roi_rgb_size);

    // Log available memory
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    ESP_LOGI(TAG, "Available PSRAM before allocation: %u bytes", psram_free);

    // Allocate in PSRAM
    s_decoded_rgb565 = static_cast<uint8_t*>(heap_caps_malloc(decoded_rgb565_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_cropped_rgb565 = static_cast<uint8_t*>(heap_caps_malloc(cropped_rgb565_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_current_gray = static_cast<uint8_t*>(heap_caps_malloc(gray_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_roi_rgb = static_cast<uint8_t*>(heap_caps_malloc(roi_rgb_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));

    if (!s_decoded_rgb565 || !s_cropped_rgb565 || !s_current_gray || !s_roi_rgb) {
        ESP_LOGE(TAG, "Failed to allocate buffers in PSRAM");
        // Free any that were allocated
        if (s_decoded_rgb565) { heap_caps_free(s_decoded_rgb565); s_decoded_rgb565 = nullptr; }
        if (s_cropped_rgb565) { heap_caps_free(s_cropped_rgb565); s_cropped_rgb565 = nullptr; }
        if (s_current_gray) { heap_caps_free(s_current_gray); s_current_gray = nullptr; }
        if (s_roi_rgb) { heap_caps_free(s_roi_rgb); s_roi_rgb = nullptr; }
        return ESP_ERR_NO_MEM;
    }

    psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    ESP_LOGI(TAG, "Buffers allocated successfully. Remaining PSRAM: %u bytes", psram_free);
    return ESP_OK;
}

/**
 * @brief Capture reference image (console command callback)
 * 
 * Captures a new reference image, saves it to SD card as reference.bmp,
 * and sets it as the reference for object detection.
 * 
 * Takes 3 images with 1 second delay between each to allow camera
 * auto-exposure/white-balance to stabilize. Uses only the last image.
 * 
 * @return 0 on success, non-zero on error
 */
static int perform_reference_capture(void)
{
    ESP_LOGI(TAG, "Capturing reference image (3 frames with stabilization)...");
    
    constexpr int NUM_WARMUP_FRAMES = 3;
    constexpr int STABILIZATION_DELAY_MS = 1000;
    
    camera_fb_t *fb = nullptr;
    esp_err_t err;
    
    // Capture multiple frames to let camera stabilize
    for (int i = 0; i < NUM_WARMUP_FRAMES; i++) {
        console_printf("Capturing frame %d/%d...\n", i + 1, NUM_WARMUP_FRAMES);
        
        // Capture JPEG frame
        fb = esp_camera_fb_get();
        if (!fb) {
            console_printf("Error: Camera capture failed (timeout) on frame %d\n", i + 1);
            return -1;
        }
        
        if (i < NUM_WARMUP_FRAMES - 1) {
            // Discard warm-up frames
            esp_camera_fb_return(fb);
            fb = nullptr;
            
            // Wait for camera to stabilize
            console_printf("Waiting %d ms for camera stabilization...\n", STABILIZATION_DELAY_MS);
            vTaskDelay(pdMS_TO_TICKS(STABILIZATION_DELAY_MS));
        }
        // Keep the last frame for processing
    }
    
    console_printf("Using final frame for reference image\n");
    
    // Decode JPEG to RGB565 (800x600)
    err = decode_jpeg_to_rgb565(fb);
    esp_camera_fb_return(fb);
    
    if (err != ESP_OK) {
        console_printf("Error: JPEG decode failed\n");
        return -2;
    }
    
    // Crop center 600x600 from decoded 800x600
    crop_center_rgb565_800_600_to_600_600(s_decoded_rgb565, s_cropped_rgb565);

    // Convert to grayscale
    image_proc_rgb565_to_gray(s_cropped_rgb565, cBlobDetector.getMemPtr(), CROPPED_SIZE, CROPPED_SIZE);

    // Save reference image to SD card
    if (sdcard_is_mounted()) {
        err = sdcard_write_gray_bmp(REFERENCE_FILENAME, cBlobDetector.getMemPtr(), CROPPED_SIZE, CROPPED_SIZE);
        if (err == ESP_OK) {
            console_printf("Saved reference image: %s\n", REFERENCE_FILENAME);
        } else {
            console_printf("Warning: Failed to save reference image to SD card\n");
        }
    } else {
        console_printf("Warning: SD card not mounted, reference image not saved\n");
    }

    s_reference_captured = true;
    console_printf("Reference image captured and set successfully\n");
    return 0;
}

/**
 * @brief Perform a single image capture and save to SD card
 * 
 * Captures 800x600 JPEG from camera and saves directly to SD card.
 * Also decodes to RGB565 for potential downstream processing.
 * 
 * @return 0 on success, non-zero on error
 */
static int perform_single_capture(void)
{
    int64_t start_time = esp_timer_get_time();

    // Capture JPEG frame
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        console_printf("Error: Camera capture failed (timeout)\n");
        return -1;
    }
    
    int64_t capture_time_ms = (esp_timer_get_time() - start_time) / 1000;
    ESP_LOGI(TAG, "JPEG capture completed in %lld ms, size: %zu bytes", capture_time_ms, fb->len);

    // Save JPEG directly to SD card (no conversion needed!)
    if (sdcard_is_mounted()) {
        s_capture_counter++;
        
        char filename[64];
        snprintf(filename, sizeof(filename), "capture_%06lu.jpg", s_capture_counter);
        
        // Save raw JPEG data directly
        esp_err_t save_err = sdcard_write_jpeg(filename, fb->buf, fb->len);
        
        int64_t total_time_ms = (esp_timer_get_time() - start_time) / 1000;
        
        if (save_err == ESP_OK) {
            console_printf("Saved JPEG: %s (%zu bytes)\n", filename, fb->len);
            console_printf("Capture time: %lld ms, Total time: %lld ms\n", capture_time_ms, total_time_ms);
        } else {
            console_printf("Error: Failed to save JPEG to SD card\n");
            esp_camera_fb_return(fb);
            return -2;
        }
    } else {
        console_printf("Warning: SD card not mounted, image not saved\n");
        console_printf("JPEG capture completed in %lld ms (%zu bytes)\n", capture_time_ms, fb->len);
    }
    
    esp_camera_fb_return(fb);
    return 0;
}

/**
 * @brief Perform a single inference on a freshly captured camera image (extended version)
 * 
 * Pipeline:
 * 1. Check if reference image is loaded
 * 2. Capture SVGA 800x600 JPEG from camera (direct, no scaling)
 * 3. Save JPEG directly to SD card
 * 4. Decode JPEG to RGB565 (800x600)
 * 5. Crop center 600x600 for processing
 * 6. Run blob detection (compare with reference)
 * 7. Save binary diff image and blob bounding box
 * 8. Extract ROI for inference based on detected blob or center
 * 
 * @return inference_cycle_result_t with blob detection and classification results
 */
static inference_cycle_result_t perform_single_inference_ex(void)
{
    inference_cycle_result_t result = {false, false, 0};
    
    // Check if reference image is loaded
    if (!s_reference_captured) {
        console_printf("Error: No reference image loaded!\n");
        console_printf("Please capture a reference image first using the 'reference' command,\n");
        console_printf("or place a 'reference.bmp' file (600x600 grayscale) on the SD card.\n");
        result.error_code = -10;
        return result;
    }

    int64_t start_time = esp_timer_get_time();

    // Capture JPEG frame
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        console_printf("Error: Camera capture failed (timeout)\n");
        result.error_code = -1;
        return result;
    }
    
    int64_t capture_time_ms = (esp_timer_get_time() - start_time) / 1000;
    ESP_LOGI(TAG, "JPEG capture: %zu bytes in %lld ms", fb->len, capture_time_ms);
    
    // Increment image counter (always, regardless of debug image saving)
    s_image_counter++;

    // Debug image saving removed - full JPEG no longer saved
    
    // Decode JPEG to RGB565 (800x600)
    int64_t decode_start = esp_timer_get_time();
    esp_err_t err = decode_jpeg_to_rgb565(fb);
    esp_camera_fb_return(fb);
    
    if (err != ESP_OK) {
        console_printf("Error: JPEG decode failed\n");
        result.error_code = -2;
        return result;
    }
    
    int64_t decode_time_ms = (esp_timer_get_time() - decode_start) / 1000;
    ESP_LOGI(TAG, "JPEG decode completed in %lld ms", decode_time_ms);
    
    // Debug image saving removed - 800x600 decoded BMP no longer saved
   
    // Crop center 600x600 from decoded 800x600
    crop_center_rgb565_800_600_to_600_600(s_decoded_rgb565, s_cropped_rgb565);
	

    // For downstream: treat cropped buffer as frame of size 600x600
    constexpr int frame_width = 600;
    constexpr int frame_height = 600;
    const uint16_t *src16 = reinterpret_cast<const uint16_t*>(s_cropped_rgb565);

    ESP_LOGI(TAG, "Processing %dx%d cropped frame", frame_width, frame_height);

    // Convert cropped RGB565 to grayscale for motion detection / saving
    image_proc_rgb565_to_gray(s_cropped_rgb565, s_current_gray, frame_width, frame_height);

    // Run blob detection to find objects that differ from reference
	BlobDetect::blob cBlob = cBlobDetector.blob_detect_process(s_current_gray );

#ifdef SHOW_OBJECTS
    // Draw detection markers on grayscale and diff images for debugging
    if ( 0 != cBlob.uCount ) 
	{
        // Draw markers on grayscale image
        draw_detection_markers_gray(s_current_gray, frame_width, frame_height,
                                    cBlob.uMinX, cBlob.uMinY,
                                    cBlob.getWidth(), cBlob.getHeight(),
                                    cBlob.getCenterX(), cBlob.getCenterY());
    }
#endif // SHOW_OBJECTS
    
    // Debug image saving removed - 600x600 grayscale BMP no longer saved
    
	if ( 0 != cBlob.uCount ) 
	{
	    result.blob_detected = true;
	    console_printf("Blob detected: bbox=(%d,%d,%d,%d), center=(%d,%d), pixels=%d\n",
	                                cBlob.uMinX, cBlob.uMinY,
	                                cBlob.getWidth(), cBlob.getHeight(),
	                                cBlob.getCenterX(), cBlob.getCenterY(), cBlob.uCount);
	} else {
        console_printf("No blob detected\n");
    }

    if ( 0 != cBlob.uCount ) 
	{
        // Center the ROI on the blob centroid, but keep within frame bounds
        int roi_start_x = cBlob.getCenterX() - INFERENCE_SIZE / 2;
        int roi_start_y = cBlob.getCenterY() - INFERENCE_SIZE / 2;
        
	    // Extract and convert ROI from RGB565 to RGB888
	    // Note: jpg2rgb565 outputs in native byte order (no swap needed)
	    for (int y = 0; y < INFERENCE_SIZE; y++) {
	        for (int x = 0; x < INFERENCE_SIZE; x++) {
	            int src_idx = (roi_start_y + y) * frame_width + (roi_start_x + x);
	            int dst_idx = y * INFERENCE_SIZE + x;
	            uint16_t pixel = src16[src_idx];
	            // RGB565 format: RRRRRGGGGGGBBBBB (native byte order from decoder)
	            s_roi_rgb[dst_idx * 3] = ((pixel >> 11) & 0x1F) << 3;      // R
	            s_roi_rgb[dst_idx * 3 + 1] = ((pixel >> 5) & 0x3F) << 2;   // G
	            s_roi_rgb[dst_idx * 3 + 2] = (pixel & 0x1F) << 3;          // B
	        }
	    }

	    // Run inference
	    inference_result_t inference_result{};
	    err = inference_run(s_roi_rgb, &inference_result);
	
	    if (err != ESP_OK) {
	        console_printf("Error: Inference failed: %s\n", esp_err_to_name(err));
	        result.error_code = -5;
	        return result;
	    }
	    
	    // Check if velutina was detected
	    if (inference_result.class_id == HORNET_CLASS_VELUTINA) {
	        result.velutina_detected = true;
	    }

	    int64_t total_time_ms = (esp_timer_get_time() - start_time) / 1000;
	
	    // Print result to console
	    console_printf("\n=== Inference Result ===\n");
	    console_printf("Class: %s\n", inference_class_name(inference_result.class_id));
	    console_printf("Confidence: %.2f%%\n", inference_result.confidence * 100.0f);
	    console_printf("Scores: other=%.4f, velutina=%.4f\n", 
	                   inference_result.class_scores[0], inference_result.class_scores[1]);
	    console_printf("Inference time: %lu ms\n", inference_result.inference_time_ms);
	    console_printf("Decode time: %lld ms, Total time: %lld ms\n", decode_time_ms, total_time_ms);
	    console_printf("========================\n");

	    // Save ROI image to SD card as BMP only if debug mode is enabled
	    if (console_is_debug_enabled() && sdcard_is_mounted()) {
	        char roi_filename[64];
	        snprintf(roi_filename, sizeof(roi_filename), "img_%06lu_roi_%s.bmp",
	                 s_image_counter, inference_class_name(inference_result.class_id));
	        
	        esp_err_t save_err = sdcard_write_rgb_bmp(roi_filename, s_roi_rgb, INFERENCE_SIZE, INFERENCE_SIZE);
	        
	        if (save_err == ESP_OK) {
	            console_printf("Saved ROI image: %s\n", roi_filename);
	        } else {
	            console_printf("Warning: Failed to save ROI image\n");
	        }
	    }
	}
	else
	{
		// Print result to console
		console_printf("\n=== No Blob detected, no inference ===\n");
		console_printf("========================\n");
	}

    return result;
}

/**
 * @brief Perform a single inference on a freshly captured camera image
 * 
 * Wrapper around perform_single_inference_ex() that returns a simple error code.
 * 
 * @return 0 on success, non-zero on error
 */
static int perform_single_inference(void)
{
    inference_cycle_result_t result = perform_single_inference_ex();
    return result.error_code;
}

#if 0
/**
 * @brief Perform inference on an image loaded from SD card
 * 
 * Pipeline:
 * 1. Check if reference image is loaded
 * 2. Read 800x600 BMP from SD card into RGB565 buffer
 * 3. Crop center 600x600 for processing
 * 4. Run blob detection (compare with reference)
 * 5. Extract ROI for inference based on detected blob or center
 * 6. Run TFLite inference
 * 
 * @param filename The BMP filename to load (800x600, 24-bit)
 * @return 0 on success, non-zero on error
 */
static int perform_inference_from_image(const char *filename)
{
    // Check if reference image is loaded
    if (!s_reference_captured) {
        console_printf("Error: No reference image loaded!\n");
        console_printf("Please capture a reference image first using the 'reference' command,\n");
        console_printf("or place a 'reference.bmp' file (600x600 grayscale) on the SD card.\n");
        return -10;
    }

    // Check SD card
    if (!sdcard_is_mounted()) {
        console_printf("Error: SD card not mounted\n");
        return -1;
    }

    // Check if file exists
    if (!sdcard_file_exists(filename)) {
        console_printf("Error: File not found: %s\n", filename);
        return -2;
    }

    int64_t start_time = esp_timer_get_time();

    // Read 800x600 BMP image from SD card into RGB565 buffer
    console_printf("Reading image: %s\n", filename);
    esp_err_t err = sdcard_read_rgb_bmp(filename, s_decoded_rgb565, 800, 600);
    if (err != ESP_OK) {
        console_printf("Error: Failed to read BMP file: %s\n", esp_err_to_name(err));
        return -3;
    }

    int64_t read_time_ms = (esp_timer_get_time() - start_time) / 1000;
    ESP_LOGI(TAG, "BMP read completed in %lld ms", read_time_ms);

    // Increment image counter
    s_image_counter++;

#if CONFIG_HORNET_SAVE_DEBUG_IMAGES
    // Save 800x600 decoded RGB565 image as BMP (for verification)
    if (sdcard_is_mounted()) {
        char decoded_filename[64];
        snprintf(decoded_filename, sizeof(decoded_filename), "img_%06lu_800x600.bmp", s_image_counter);
        
        esp_err_t save_err = sdcard_write_rgb565_bmp(decoded_filename, s_decoded_rgb565, 800, 600);
        if (save_err == ESP_OK) {
            console_printf("Saved decoded: %s\n", decoded_filename);
        } else {
            console_printf("Warning: Failed to save 800x600 image\n");
        }
    }
#endif // CONFIG_HORNET_SAVE_DEBUG_IMAGES
    
    // Crop center 600x600 from decoded 800x600
    crop_center_rgb565_800_600_to_600_600(s_decoded_rgb565, s_cropped_rgb565);

    // For downstream: treat cropped buffer as frame of size 600x600
    constexpr int frame_width = 600;
    constexpr int frame_height = 600;
    const uint16_t *src16 = reinterpret_cast<const uint16_t*>(s_cropped_rgb565);

    ESP_LOGI(TAG, "Processing %dx%d cropped frame", frame_width, frame_height);
    
    // Convert cropped RGB565 to grayscale for motion detection / saving
    image_proc_rgb565_to_gray(s_cropped_rgb565, s_current_gray, frame_width, frame_height);

    // Run blob detection to find objects that differ from reference
    blob_result_t blob_result{};
    err = blob_detect_process(s_current_gray, frame_width, frame_height, &blob_result);

#ifdef SHOW_OBJECTS
    // Draw detection markers on grayscale and diff images for debugging
    if (blob_result.blob_found) {
        // Draw markers on grayscale image
        draw_detection_markers_gray(s_current_gray, frame_width, frame_height,
                                    blob_result.bounding_x, blob_result.bounding_y,
                                    blob_result.bounding_width, blob_result.bounding_height,
                                    blob_result.centroid_x, blob_result.centroid_y);
        
        // Draw markers on diff image (need to cast away const for drawing)
        uint8_t *diff_image_rw = const_cast<uint8_t*>(blob_detect_get_diff_image());
        if (diff_image_rw != nullptr) {
            draw_detection_markers_gray(diff_image_rw, frame_width, frame_height,
                                        blob_result.bounding_x, blob_result.bounding_y,
                                        blob_result.bounding_width, blob_result.bounding_height,
                                        blob_result.centroid_x, blob_result.centroid_y);
        }
    }
#endif // SHOW_OBJECTS

    // Print blob detection result to console (always)
    if (blob_result.blob_found) {
        console_printf("Blob detected: bbox=(%d,%d,%d,%d), center=(%d,%d), pixels=%d\n",
                      blob_result.bounding_x, blob_result.bounding_y,
                      blob_result.bounding_width, blob_result.bounding_height,
                      blob_result.centroid_x, blob_result.centroid_y,
                      blob_result.blob_pixel_count);
    } else {
        console_printf("No blob detected\n");
    }

#if CONFIG_HORNET_SAVE_DEBUG_IMAGES
    // Save 600x600 grayscale image as BMP (with markers if SHOW_OBJECTS enabled)
    if (sdcard_is_mounted()) {
        char gray_filename[64];
        snprintf(gray_filename, sizeof(gray_filename), "img_%06lu_600x600_gray.bmp", s_image_counter);
        
        esp_err_t save_err = sdcard_write_gray_bmp(gray_filename, s_current_gray, frame_width, frame_height);
        if (save_err == ESP_OK) {
            console_printf("Saved grayscale: %s\n", gray_filename);
        } else {
            console_printf("Warning: Failed to save 600x600 grayscale image\n");
        }
    }

    // Save binary difference image to SD card (with markers if SHOW_OBJECTS enabled)
    if (sdcard_is_mounted()) {
        const uint8_t *diff_image = blob_detect_get_diff_image();
        if (diff_image != nullptr) {
            char diff_filename[64];
            snprintf(diff_filename, sizeof(diff_filename), "img_%06lu_diff.bmp", s_image_counter);
            
            esp_err_t save_err = sdcard_write_gray_bmp(diff_filename, diff_image, frame_width, frame_height);
            if (save_err == ESP_OK) {
                console_printf("Saved diff image: %s\n", diff_filename);
            } else {
                console_printf("Warning: Failed to save diff image\n");
            }
        }
        
        // Save blob detection result (bounding box) to text file
        char blob_filename[64];
        snprintf(blob_filename, sizeof(blob_filename), "img_%06lu_blob.txt", s_image_counter);
        char blob_text[256];
        if (blob_result.blob_found) {
            snprintf(blob_text, sizeof(blob_text),
                     "blob_found=true\n"
                     "bounding_x=%d\n"
                     "bounding_y=%d\n"
                     "bounding_width=%d\n"
                     "bounding_height=%d\n"
                     "centroid_x=%d\n"
                     "centroid_y=%d\n"
                     "pixel_count=%d\n",
                     blob_result.bounding_x,
                     blob_result.bounding_y,
                     blob_result.bounding_width,
                     blob_result.bounding_height,
                     blob_result.centroid_x,
                     blob_result.centroid_y,
                     blob_result.blob_pixel_count);
        } else {
            snprintf(blob_text, sizeof(blob_text), "blob_found=false\n");
        }
        sdcard_write_text(blob_filename, blob_text);
    }
#endif // CONFIG_HORNET_SAVE_DEBUG_IMAGES

    // Determine ROI for inference: use blob centroid if found, otherwise use center
    int roi_start_x, roi_start_y;
    if (blob_result.blob_found) {
        // Center the ROI on the blob centroid, but keep within frame bounds
        roi_start_x = blob_result.centroid_x - INFERENCE_SIZE / 2;
        roi_start_y = blob_result.centroid_y - INFERENCE_SIZE / 2;
        
        // Clamp to frame boundaries
        if (roi_start_x < 0) roi_start_x = 0;
        if (roi_start_y < 0) roi_start_y = 0;
        if (roi_start_x + INFERENCE_SIZE > frame_width) roi_start_x = frame_width - INFERENCE_SIZE;
        if (roi_start_y + INFERENCE_SIZE > frame_height) roi_start_y = frame_height - INFERENCE_SIZE;
        
        ESP_LOGI(TAG, "Using blob-centered ROI at (%d, %d)", roi_start_x, roi_start_y);
    } else {
        // No blob found, use center of frame
        roi_start_x = (frame_width - INFERENCE_SIZE) / 2;
        roi_start_y = (frame_height - INFERENCE_SIZE) / 2;
        ESP_LOGI(TAG, "No blob found, using center ROI at (%d, %d)", roi_start_x, roi_start_y);
    }

    // Extract and convert ROI from RGB565 to RGB888
    for (int y = 0; y < INFERENCE_SIZE; y++) {
        for (int x = 0; x < INFERENCE_SIZE; x++) {
            int src_idx = (roi_start_y + y) * frame_width + (roi_start_x + x);
            int dst_idx = y * INFERENCE_SIZE + x;
            uint16_t pixel = src16[src_idx];
            // RGB565 format: RRRRRGGGGGGBBBBB
            s_roi_rgb[dst_idx * 3] = ((pixel >> 11) & 0x1F) << 3;      // R
            s_roi_rgb[dst_idx * 3 + 1] = ((pixel >> 5) & 0x3F) << 2;   // G
            s_roi_rgb[dst_idx * 3 + 2] = (pixel & 0x1F) << 3;          // B
        }
    }

    // Run inference
    inference_result_t inference_result{};
    err = inference_run(s_roi_rgb, &inference_result);

    if (err != ESP_OK) {
        console_printf("Error: Inference failed: %s\n", esp_err_to_name(err));
        return -5;
    }

    int64_t total_time_ms = (esp_timer_get_time() - start_time) / 1000;

    // Print result to console
    console_printf("\n=== Inference Result (from %s) ===\n", filename);
    console_printf("Class: %s\n", inference_class_name(inference_result.class_id));
    console_printf("Confidence: %.2f%%\n", inference_result.confidence * 100.0f);
    console_printf("Scores: other=%.4f, velutina=%.4f\n", 
                   inference_result.class_scores[0], inference_result.class_scores[1]);
    console_printf("Inference time: %lu ms\n", inference_result.inference_time_ms);
    console_printf("Read time: %lld ms, Total time: %lld ms\n", read_time_ms, total_time_ms);
    console_printf("========================\n");

#if CONFIG_HORNET_SAVE_DEBUG_IMAGES
    // Save ROI image to SD card as BMP (small 128x128 file)
    if (sdcard_is_mounted()) {
        char roi_filename[64];
        snprintf(roi_filename, sizeof(roi_filename), "img_%06lu_roi_%s.bmp",
                 s_image_counter, inference_class_name(inference_result.class_id));
        
        esp_err_t save_err = sdcard_write_rgb_bmp(roi_filename, s_roi_rgb, INFERENCE_SIZE, INFERENCE_SIZE);
        
        if (save_err == ESP_OK) {
            console_printf("Saved ROI image: %s\n", roi_filename);
        } else {
            console_printf("Warning: Failed to save ROI image\n");
        }
        
        // Save result text
        char result_filename[64];
        snprintf(result_filename, sizeof(result_filename), "img_%06lu_result.txt", s_image_counter);
        char result_text[256];
        snprintf(result_text, sizeof(result_text),
                 "source=%s\nclass=%s\nconfidence=%.4f\nother_score=%.4f\nvelutina_score=%.4f\ninference_ms=%lu\nread_ms=%lld\ntotal_ms=%lld\n",
                 filename,
                 inference_class_name(inference_result.class_id),
                 inference_result.confidence,
                 inference_result.class_scores[0],
                 inference_result.class_scores[1],
                 inference_result.inference_time_ms,
                 read_time_ms,
                 total_time_ms);
        sdcard_write_text(result_filename, result_text);
    }
#endif // CONFIG_HORNET_SAVE_DEBUG_IMAGES

    return 0;
}
#endif // 0

/**
 * @brief Check if a key has been pressed (non-blocking)
 * 
 * @return true if a key was pressed, false otherwise
 */
static bool check_key_pressed(void)
{
    uint8_t ch;
    int len = uart_read_bytes(static_cast<uart_port_t>(CONFIG_HORNET_CONSOLE_UART_NUM), &ch, 1, 0);
    return (len > 0);
}

// Auto-refresh reference image interval (number of images)
constexpr uint32_t AUTO_REFERENCE_INTERVAL = 30;

/**
 * @brief Run continuous inference loop
 * 
 * Runs inference in a loop with 100ms delay between cycles.
 * Can be interrupted by pressing any key.
 * Takes a new reference image every 30 cycles, but postpones if velutina was detected.
 * 
 * @return 0 on success, non-zero on initial error
 */
static int perform_auto_inference(void)
{
    // Check if reference image is loaded
    if (!s_reference_captured) {
        console_printf("Error: No reference image loaded!\n");
        console_printf("Please capture a reference image first using the 'reference' command,\n");
        console_printf("or place a 'reference.bmp' file (600x600 grayscale) on the SD card.\n");
        return -10;
    }

    console_printf("\n");
    console_printf("==============================================\n");
    console_printf("  AUTO INFERENCE MODE - CONTINUOUS LOOP\n");
    console_printf("  Press any key to stop\n");
    console_printf("  Reference refresh every %lu images\n", AUTO_REFERENCE_INTERVAL);
    console_printf("==============================================\n\n");

    uint32_t cycle_count = 0;
    uint32_t images_since_reference = 0;
    bool reference_refresh_pending = false;

    while (true) {
        // Check for key press to stop auto mode
        if (check_key_pressed()) {
            console_printf("\n");
            console_printf("==============================================\n");
            console_printf("  AUTO MODE STOPPED BY USER\n");
            console_printf("  Completed %lu cycles\n", cycle_count);
            console_printf("==============================================\n");
            return 0;
        }
        
        cycle_count++;
        images_since_reference++;
        
        console_printf("\n--- Auto cycle #%lu (images since ref: %lu) ---\n", 
                      cycle_count, images_since_reference);
        
        // Run inference and get detailed result
        inference_cycle_result_t inference_result = perform_single_inference_ex();
        
        if (inference_result.error_code != 0) {
            console_printf("Warning: Inference cycle #%lu failed with error %d, continuing...\n", 
                          cycle_count, inference_result.error_code);
        }
        
        // Check if we should refresh the reference image
        if (images_since_reference >= AUTO_REFERENCE_INTERVAL) {
            reference_refresh_pending = true;
        }
        
        // Try to refresh reference if pending
        if (reference_refresh_pending) {
            // Only refresh if no blob detected OR blob detected but NOT velutina
            bool can_refresh = !inference_result.blob_detected || 
                              (inference_result.blob_detected && !inference_result.velutina_detected);
            
            if (can_refresh) {
                console_printf("\n--- Refreshing reference image (after %lu images) ---\n", 
                              images_since_reference);
                int ref_ret = perform_reference_capture();
                if (ref_ret == 0) {
                    console_printf("Reference image refreshed successfully\n");
                    images_since_reference = 0;
                    reference_refresh_pending = false;
                } else {
                    console_printf("Warning: Reference refresh failed (error %d), will retry\n", ref_ret);
                }
            } else {
                console_printf("Reference refresh postponed (velutina detected)\n");
            }
        }

        // 100ms delay between cycles
        vTaskDelay(pdMS_TO_TICKS(100));
    }

    // Never reached
    return 0;
}

/**
 * @brief Console task for command processing
 */
static void console_task(void *pvParameters)
{
    while (true) {
        console_serial_process();
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

extern "C" void app_main()
{
    ESP_LOGI(TAG, "Hornet ESP32 Detection System starting...");
    ESP_LOGI(TAG, "Free heap: %lu, Free PSRAM: %lu",
             esp_get_free_heap_size(), heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    esp_err_t ret;

    // Initialize console command system
    version_info_t version{};
    version.version = SYSTEM_VERSION;
    
    ret = console_init(&version, perform_single_inference, perform_single_capture, perform_reference_capture, perform_auto_inference);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Console init failed");
    }

    // Initialize serial console
    ret = console_serial_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Serial console init failed");
    }

    // Initialize SD card
    ret = sdcard_init();
    if (ret != ESP_OK) {
        ESP_LOGW(TAG, "SD card init failed, continuing without storage");
    }

    // Initialize image processing
    ret = image_proc_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Image processing init failed");
        return;
    }

    // Initialize inference engine
    ret = inference_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Inference init failed");
        return;
    }

    // Initialize camera
    ret = camera_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Camera init failed");
        return;
    }

    // Allocate working buffers
    ret = allocate_buffers();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Buffer allocation failed");
        return;
    }

#ifndef CONFIG_HORNET_DEBUG_MODE
    // Configure GPIO output in production mode
    gpio_config_t io_conf{};
    io_conf.pin_bit_mask = (1ULL << CONFIG_HORNET_GPIO_OUTPUT_PIN);
    io_conf.mode = GPIO_MODE_OUTPUT;
    io_conf.pull_up_en = GPIO_PULLUP_DISABLE;
    io_conf.pull_down_en = GPIO_PULLDOWN_DISABLE;
    io_conf.intr_type = GPIO_INTR_DISABLE;
    
    gpio_config(&io_conf);
    gpio_set_level(static_cast<gpio_num_t>(CONFIG_HORNET_GPIO_OUTPUT_PIN), 0);
    ESP_LOGI(TAG, "GPIO %d configured for detection output", CONFIG_HORNET_GPIO_OUTPUT_PIN);
#endif

	ESP_LOGI(TAG, "System Version: %s", SYSTEM_VERSION );
    ESP_LOGI(TAG, "System initialization complete");
    ESP_LOGI(TAG, "Free heap: %lu, Free PSRAM: %lu",
             esp_get_free_heap_size(), heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    // Capture initial reference image on startup
    ESP_LOGI(TAG, "Capturing initial reference image...");
    console_printf("Capturing initial reference image on startup...\n");
    ret = perform_reference_capture();
    if (ret != 0) {
        ESP_LOGW(TAG, "Initial reference capture failed (error %d), continuing anyway", ret);
        console_printf("Warning: Initial reference capture failed, use 'reference' manually if needed\n");
    } else {
        ESP_LOGI(TAG, "Initial reference image captured successfully");
    }

    // Start console task with larger stack for inference operations
    xTaskCreate(console_task, "console", 8192, nullptr, 5, nullptr);
    
    ESP_LOGI(TAG, "System ready. Type 'help' for available commands.");
    console_printf("> ");
}
