#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cassert>

#include "esp_err.h"
#include "file_io.h"
#include "image_proc.h"
#include "blobdetect.h"
#include "inference.h"
#include "consts.hpp"

#include "timing.hpp"


static uint64_t g_uBefore = 0;

static void startTimeMeasurement()
{
    g_uBefore = getCurrentTimeInNanoSeconds();
}

static void endTimeMeasurement()
{
    uint64_t uDelay = getCurrentTimeInNanoSeconds()  - g_uBefore;
    printf("### TIME MEASUREMENT: %lu ns\n", uDelay );
}


int main(int, char**)
{
    // Parse command line for data directory

    esp_err_t err;
       
    // Initialize inference (stub)
    err = inference_init();
    if (err != ESP_OK) {
        std::fprintf(stderr, "Failed to initialize inference\n");
        return 1;
    }
    
    // ========================================================================
    // Allocate working buffers
    // ========================================================================
    
    // Reference grayscale image (600x600, 8-bit)
    uint8_t *reference_gray = new uint8_t[CROPPED_SIZE * CROPPED_SIZE];
    
    // Original test image RGB565 (800x600, 16-bit) - matches ESP32 camera capture
    uint8_t *original_rgb565 = new uint8_t[ORIGINAL_WIDTH * ORIGINAL_HEIGHT * 2];
    
    // Cropped test image RGB565 (600x600, 16-bit) - center crop for processing
    uint8_t *test_rgb565 = new uint8_t[CROPPED_SIZE * CROPPED_SIZE * 2];
    
    // Test image grayscale (600x600, 8-bit)
    uint8_t *test_gray = new uint8_t[CROPPED_SIZE * CROPPED_SIZE];
    
    // ROI for inference (128x128, 16-bit RGB565)
    uint8_t *roi_rgb565 = new uint8_t[INFERENCE_SIZE * INFERENCE_SIZE * 2];
    
    if (!reference_gray || !original_rgb565 || !test_rgb565 || !test_gray || !roi_rgb565) {
        std::fprintf(stderr, "Failed to allocate buffers\n");
        return 1;
    }
    
    // ========================================================================
    // Step 1: Load reference image
    // ========================================================================
    
    std::printf("Loading reference image: %s\n", REFERENCE_FILENAME);
    
    if (!file_io_file_exists(REFERENCE_FILENAME)) {
        std::fprintf(stderr, "Reference image not found: %s\n", REFERENCE_FILENAME);
        std::fprintf(stderr, "Please place a 600x600 8-bit grayscale BMP in the data directory.\n");
        return 1;
    }
    
    err = file_io_read_gray_bmp(REFERENCE_FILENAME, reference_gray, CROPPED_SIZE, CROPPED_SIZE);
    if (err != ESP_OK) {
        std::fprintf(stderr, "Failed to read reference image: %s\n", esp_err_to_name(err));
        return 1;
    }
    
    //dh a blob detector
    BlobDetect cBlobDetect( reference_gray );



    std::printf("Reference image loaded successfully.\n\n");
    
    // ========================================================================
    // Step 2: Load test image
    // ========================================================================
    
    std::printf("Loading test image: %s\n", TEST_IMAGE_FILENAME);
    
    if (!file_io_file_exists(TEST_IMAGE_FILENAME)) {
        std::fprintf(stderr, "Test image not found: %s\n", TEST_IMAGE_FILENAME);
        std::fprintf(stderr, "Please place an 800x600 24-bit RGB BMP in the data directory.\n");
        return 1;
    }
    
    // Load original 800x600 image as RGB565 (matches ESP32 camera SVGA capture)
    err = file_io_read_rgb565_bmp(TEST_IMAGE_FILENAME, original_rgb565, ORIGINAL_WIDTH, ORIGINAL_HEIGHT);
    if (err != ESP_OK) {
        std::fprintf(stderr, "Failed to read test image: %s\n", esp_err_to_name(err));
        return 1;
    }
    
    std::printf("Test image loaded successfully (800x600 RGB565).\n\n");
    
    // ========================================================================
    // Step 2b: Crop center 600x600 from 800x600 (like ESP32 does)
    // ========================================================================
    
    std::printf("Cropping center 600x600 from 800x600 (RGB565)...\n");
    startTimeMeasurement();

    int cropped_size_out = 0;
    err = image_proc_crop_center_square(original_rgb565, ORIGINAL_WIDTH, ORIGINAL_HEIGHT,
                                         2, test_rgb565, &cropped_size_out);
    if (err != ESP_OK) {
        std::fprintf(stderr, "Failed to crop image: %s\n", esp_err_to_name(err));
        return 1;
    }
    
    endTimeMeasurement();
    std::printf("Cropped to %dx%d.\n\n", cropped_size_out, cropped_size_out);

    // ========================================================================
    // Step 3: Convert test image to grayscale
    // ========================================================================
    
    std::printf("Converting test image (RGB565) to grayscale...\n");
    startTimeMeasurement();

    err = image_proc_rgb565_to_gray(test_rgb565, test_gray, CROPPED_SIZE, CROPPED_SIZE);
    if (err != ESP_OK) {
        std::fprintf(stderr, "Failed to convert to grayscale\n");
        return 1;
    }
    endTimeMeasurement();

    // Save grayscale test image
    err = file_io_write_gray_bmp(OUTPUT_GRAY_FILENAME, test_gray, CROPPED_SIZE, CROPPED_SIZE);
    if (err == ESP_OK) {
        std::printf("Saved: %s\n", OUTPUT_GRAY_FILENAME);
    }
    
    std::printf("\n");
    
    // ========================================================================
    // Step 4: Run blob detection
    // ========================================================================
    
    std::printf("Running blob detection...\n");
    std::printf("  Threshold: %d\n", BlobDetect::uDifferenceThreshold);
    std::printf("  Min blob pixels: %d\n", BlobDetect::uBlobSizeThreshold);


startTimeMeasurement();

BlobDetect::blob cBlob;
//for ( int i = 0; i < 10000; ++i )
{
    cBlob = cBlobDetect.blob_detect_process(test_gray);
}

endTimeMeasurement();
//printf( "/ 10000 !!!\n" );

    if ( 0 != cBlob.uCount )
    {
        // ========================================================================
        // Step 5: Extract ROI for inference
        // ========================================================================

        std::printf("Extracting ROI (%dx%d) centered at (%d, %d)...\n",
                   INFERENCE_SIZE, INFERENCE_SIZE,
                    cBlob.getCenterX(), cBlob.getCenterY());

startTimeMeasurement();

        err = image_proc_extract_roi_rgb565(test_rgb565, CROPPED_SIZE, CROPPED_SIZE,
                                            cBlob.getCenterX(), cBlob.getCenterY(),
                                            INFERENCE_SIZE, roi_rgb565);
        if (err != ESP_OK) {
            std::fprintf(stderr, "Failed to extract ROI: %s\n", esp_err_to_name(err));
            return 1;
        }

endTimeMeasurement();

        // Save ROI (convert RGB565 to 24-bit BMP for viewing)
        err = file_io_write_rgb565_bmp(OUTPUT_ROI_FILENAME, roi_rgb565, INFERENCE_SIZE, INFERENCE_SIZE);
        if (err == ESP_OK) {
            std::printf("Saved: %s\n", OUTPUT_ROI_FILENAME);
        }

        std::printf("\n");

        // ========================================================================
        // Step 6: Run inference (stub)
        // ========================================================================

        std::printf("Running inference (stub)...\n");

        inference_result_t inf_result;
        err = inference_run(roi_rgb565, &inf_result);
        if (err == ESP_OK) {
            std::printf("Inference result: %s (confidence: %.2f)\n",
                        inference_class_name(inf_result.class_id),
                        inf_result.confidence);
        }

        std::printf("\n");
    }

    // ========================================================================
    // Cleanup
    // ========================================================================
    
    std::printf("=== Processing complete ===\n");
    std::printf("\nOutput files:\n");
    std::printf("  %s - Test image in grayscale\n", OUTPUT_GRAY_FILENAME);
    std::printf("  %s - Binary diff with detection markers\n", OUTPUT_DIFF_FILENAME);
    std::printf("  %s - Extracted ROI for inference\n", OUTPUT_ROI_FILENAME);
    
    delete[] reference_gray;
    delete[] original_rgb565;
    delete[] test_rgb565;
    delete[] test_gray;
    delete[] roi_rgb565;
    
    inference_deinit();
    
    return 0;
}
