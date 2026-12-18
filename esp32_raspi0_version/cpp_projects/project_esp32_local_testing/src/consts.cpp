#include "consts.hpp"

//! the base path
const std::string strBasePath = "/home/didi/projekte/erni/asian_hornet_projects/cpp/project_esp32_local_testing/data";

// Image sizes (matching ESP32 camera capture)
const int ORIGINAL_WIDTH = 800;         // Camera capture width (SVGA)
const int ORIGINAL_HEIGHT = 600;        // Camera capture height (SVGA)
const int INFERENCE_SIZE = 128;         // Model input size

// File paths (relative to data directory)
const char *REFERENCE_FILENAME = "reference.bmp";
const char *TEST_IMAGE_FILENAME = "test_image.bmp";  // 24-bit RGB

// Output filenames
const char *OUTPUT_DIFF_FILENAME = "output_diff.bmp";
const char *OUTPUT_ROI_FILENAME = "output_roi.bmp";
const char *OUTPUT_GRAY_FILENAME = "output_test_gray.bmp";
