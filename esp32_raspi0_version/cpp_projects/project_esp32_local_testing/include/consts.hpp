#ifndef _consts_hpp_
#define _consts_hpp_

#include <string>
#include <cstdint>

//! the base path
extern const std::string strBasePath;

#define CROPPED_SIZE    (600)

// Image sizes (matching ESP32 camera capture)
extern const int ORIGINAL_WIDTH;
extern const int ORIGINAL_HEIGHT;
extern const int INFERENCE_SIZE;

// File paths (relative to data directory)
extern const char *REFERENCE_FILENAME;
extern const char *TEST_IMAGE_FILENAME;

// Output filenames
extern const char *OUTPUT_DIFF_FILENAME;
extern const char *OUTPUT_ROI_FILENAME;
extern const char *OUTPUT_GRAY_FILENAME;

#endif // _consts_hpp_
