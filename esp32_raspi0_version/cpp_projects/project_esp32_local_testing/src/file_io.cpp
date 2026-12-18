/**
 * @file file_io.cpp
 * @brief File I/O implementation for local testing
 * 
 * Adapted from ESP32 sdcard.cpp - uses the same BMP format logic
 * but with standard filesystem operations instead of ESP-IDF VFS.
 */

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <sys/stat.h>
#include <string>

#include "esp_log.h"
#include "file_io.h"
#include "consts.hpp"

static const char *TAG = "file_io";

// BMP file header structures (packed) - same as ESP32 version
#pragma pack(push, 1)
struct BmpFileHeader {
    uint16_t type;              // Magic identifier: 0x4D42 ("BM")
    uint32_t size;              // File size in bytes
    uint16_t reserved1;         // Not used
    uint16_t reserved2;         // Not used
    uint32_t offset;            // Offset to image data in bytes
    
    BmpFileHeader(uint32_t file_size, uint32_t data_offset)
        : type(0x4D42)
        , size(file_size)
        , reserved1(0)
        , reserved2(0)
        , offset(data_offset)
    {}
    
    BmpFileHeader() : type(0), size(0), reserved1(0), reserved2(0), offset(0) {}
};

struct BmpInfoHeader {
    uint32_t size;              // Header size in bytes (40)
    int32_t width;              // Width of image
    int32_t height;             // Height of image (negative = top-down)
    uint16_t planes;            // Number of color planes (1)
    uint16_t bits;              // Bits per pixel
    uint32_t compression;       // Compression type (0 = none)
    uint32_t imagesize;         // Image size (may be 0 for uncompressed)
    int32_t xresolution;        // Preferred resolution in pixels/meter
    int32_t yresolution;        // Preferred resolution in pixels/meter
    uint32_t ncolors;           // Number of colors in palette
    uint32_t importantcolors;   // Important colors
    
    BmpInfoHeader(int32_t w, int32_t h, uint32_t img_size)
        : size(sizeof(BmpInfoHeader))
        , width(w)
        , height(-h)  // Negative = top-down (matches our RGB data order)
        , planes(1)
        , bits(24)
        , compression(0)
        , imagesize(img_size)
        , xresolution(2835)  // 72 DPI
        , yresolution(2835)
        , ncolors(0)
        , importantcolors(0)
    {}
    
    BmpInfoHeader() 
        : size(0), width(0), height(0), planes(0), bits(0)
        , compression(0), imagesize(0), xresolution(0), yresolution(0)
        , ncolors(0), importantcolors(0) 
    {}
};
#pragma pack(pop)

namespace {

/**
 * @brief Build full path from filename
 */
std::string build_path(const char *filename)
{
    return strBasePath + "/" + filename;
}

} // anonymous namespace

extern "C" {

esp_err_t file_io_write_gray_bmp(const char *filename, const uint8_t *gray_data,
                                  int width, int height)
{
    if (filename == nullptr || gray_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    std::string path = build_path(filename);

    ESP_LOGI(TAG, "Writing grayscale BMP: %s", path.c_str());
    FILE *f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path.c_str(), errno, strerror(errno));
        return ESP_FAIL;
    }

    // 8-bit BMP requires a color palette (256 entries, 4 bytes each)
    constexpr int PALETTE_SIZE = 256 * 4;  // 1024 bytes
    
    // BMP row padding (rows must be multiple of 4 bytes)
    int row_size = width;  // 1 byte per pixel for 8-bit
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;
    
    // Prepare headers
    uint32_t data_offset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader) + PALETTE_SIZE;
    uint32_t file_size = data_offset + padded_row_size * height;
    
    BmpFileHeader file_header(file_size, data_offset);
    
    // For 8-bit grayscale, we need to modify the info header
    BmpInfoHeader info_header(width, height, padded_row_size * height);
    info_header.bits = 8;  // 8 bits per pixel
    info_header.ncolors = 256;  // 256 palette entries

    // Write headers
    fwrite(&file_header, sizeof(file_header), 1, f);
    fwrite(&info_header, sizeof(info_header), 1, f);

    // Write grayscale palette (256 entries: 0,0,0,0 to 255,255,255,0)
    for (int i = 0; i < 256; i++) {
        uint8_t palette_entry[4] = {
            static_cast<uint8_t>(i),  // Blue
            static_cast<uint8_t>(i),  // Green
            static_cast<uint8_t>(i),  // Red
            0                          // Reserved
        };
        fwrite(palette_entry, 4, 1, f);
    }

    // Write pixel data row by row
    uint8_t pad_bytes[3] = {0, 0, 0};
    
    for (int y = 0; y < height; y++) {
        // Write one row of grayscale data
        fwrite(&gray_data[y * width], width, 1, f);
        // Write padding bytes
        if (padding > 0) {
            fwrite(pad_bytes, padding, 1, f);
        }
    }

    fclose(f);

    ESP_LOGI(TAG, "Saved grayscale BMP: %s (%dx%d, %u bytes)", 
             filename, width, height, file_size);
    return ESP_OK;
}

esp_err_t file_io_write_rgb_bmp(const char *filename, const uint8_t *rgb_data,
                                 int width, int height)
{
    if (filename == nullptr || rgb_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    std::string path = build_path(filename);

    ESP_LOGI(TAG, "Writing RGB BMP: %s", path.c_str());
    FILE *f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path.c_str(), errno, strerror(errno));
        return ESP_FAIL;
    }

    // BMP row padding (rows must be multiple of 4 bytes)
    int row_size = width * 3;
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;
    
    // Prepare headers
    uint32_t data_offset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);
    uint32_t file_size = data_offset + padded_row_size * height;
    
    BmpFileHeader file_header(file_size, data_offset);
    BmpInfoHeader info_header(width, height, padded_row_size * height);

    // Write headers
    fwrite(&file_header, sizeof(file_header), 1, f);
    fwrite(&info_header, sizeof(info_header), 1, f);

    // Write pixel data (RGB -> BGR for BMP)
    uint8_t pad_bytes[3] = {0, 0, 0};
    uint8_t bgr[3];
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const uint8_t *pixel = &rgb_data[(y * width + x) * 3];
            // Convert RGB to BGR
            bgr[0] = pixel[2];  // B
            bgr[1] = pixel[1];  // G
            bgr[2] = pixel[0];  // R
            fwrite(bgr, 3, 1, f);
        }
        // Write padding bytes
        if (padding > 0) {
            fwrite(pad_bytes, padding, 1, f);
        }
    }

    fclose(f);

    ESP_LOGI(TAG, "Saved RGB BMP: %s (%dx%d, %u bytes)", 
             filename, width, height, file_size);
    return ESP_OK;
}

esp_err_t file_io_write_rgb565_bmp(const char *filename, const uint8_t *rgb565_data,
                                    int width, int height)
{
    if (filename == nullptr || rgb565_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    std::string path = build_path(filename);

    ESP_LOGI(TAG, "Writing RGB565 as 24-bit BMP: %s", path.c_str());
    FILE *f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path.c_str(), errno, strerror(errno));
        return ESP_FAIL;
    }

    // BMP row padding (rows must be multiple of 4 bytes)
    // Output is 24-bit BMP (3 bytes per pixel)
    int row_size = width * 3;
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;
    
    // Prepare headers
    uint32_t data_offset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);
    uint32_t file_size = data_offset + padded_row_size * height;
    
    BmpFileHeader file_header(file_size, data_offset);
    BmpInfoHeader info_header(width, height, padded_row_size * height);

    // Write headers
    fwrite(&file_header, sizeof(file_header), 1, f);
    fwrite(&info_header, sizeof(info_header), 1, f);

    // Convert RGB565 to 24-bit BGR for BMP output
    const uint16_t *rgb565_in = reinterpret_cast<const uint16_t*>(rgb565_data);
    uint8_t pad_bytes[3] = {0, 0, 0};
    uint8_t bgr[3];
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint16_t pixel = rgb565_in[y * width + x];
            
            // RGB565 format: RRRRRGGGGGGBBBBB
            // Extract and expand to 8 bits
            uint8_t r = ((pixel >> 11) & 0x1F) << 3;  // 5 bits -> 8 bits
            uint8_t g = ((pixel >> 5) & 0x3F) << 2;   // 6 bits -> 8 bits
            uint8_t b = (pixel & 0x1F) << 3;          // 5 bits -> 8 bits
            
            // BMP uses BGR order
            bgr[0] = b;
            bgr[1] = g;
            bgr[2] = r;
            fwrite(bgr, 3, 1, f);
        }
        // Write padding bytes
        if (padding > 0) {
            fwrite(pad_bytes, padding, 1, f);
        }
    }

    fclose(f);

    ESP_LOGI(TAG, "Saved RGB565 as BMP: %s (%dx%d, %u bytes)", 
             filename, width, height, file_size);
    return ESP_OK;
}

esp_err_t file_io_read_gray_bmp(const char *filename, uint8_t *gray_data,
                                 int expected_width, int expected_height)
{
    if (filename == nullptr || gray_data == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    std::string path = build_path(filename);

    ESP_LOGI(TAG, "Reading grayscale BMP: %s", path.c_str());
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path.c_str(), errno, strerror(errno));
        return ESP_FAIL;
    }

    // Read and validate BMP file header
    BmpFileHeader file_header;
    if (fread(&file_header, sizeof(file_header), 1, f) != 1) {
        ESP_LOGE(TAG, "Failed to read BMP file header");
        fclose(f);
        return ESP_FAIL;
    }

    if (file_header.type != 0x4D42) {  // "BM"
        ESP_LOGE(TAG, "Invalid BMP magic: 0x%04X", file_header.type);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    // Read info header
    BmpInfoHeader info_header;
    if (fread(&info_header, sizeof(info_header), 1, f) != 1) {
        ESP_LOGE(TAG, "Failed to read BMP info header");
        fclose(f);
        return ESP_FAIL;
    }

    // Validate dimensions (height can be negative for top-down)
    int width = info_header.width;
    int height = (info_header.height < 0) ? -info_header.height : info_header.height;
    bool top_down = (info_header.height < 0);

    if (width != expected_width || height != expected_height) {
        ESP_LOGE(TAG, "BMP dimensions mismatch: expected %dx%d, got %dx%d",
                 expected_width, expected_height, width, height);
        fclose(f);
        return ESP_ERR_INVALID_SIZE;
    }

    if (info_header.bits != 8) {
        ESP_LOGE(TAG, "BMP is not 8-bit grayscale: %d bits", info_header.bits);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    // Seek to pixel data
    if (fseek(f, file_header.offset, SEEK_SET) != 0) {
        ESP_LOGE(TAG, "Failed to seek to pixel data");
        fclose(f);
        return ESP_FAIL;
    }

    // Calculate row padding
    int row_size = width;
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;

    // Read pixel data
    uint8_t *row_buffer = new uint8_t[padded_row_size];
    if (row_buffer == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate row buffer");
        fclose(f);
        return ESP_ERR_NO_MEM;
    }

    for (int y = 0; y < height; y++) {
        if (fread(row_buffer, padded_row_size, 1, f) != 1) {
            ESP_LOGE(TAG, "Failed to read row %d", y);
            delete[] row_buffer;
            fclose(f);
            return ESP_FAIL;
        }

        // Copy to output buffer (handle top-down vs bottom-up)
        int dst_y = top_down ? y : (height - 1 - y);
        std::memcpy(&gray_data[dst_y * width], row_buffer, width);
    }

    delete[] row_buffer;
    fclose(f);

    ESP_LOGI(TAG, "Read grayscale BMP: %s (%dx%d)", filename, width, height);
    return ESP_OK;
}

esp_err_t file_io_read_rgb565_bmp(const char *filename, uint8_t *rgb565_data,
                                   int expected_width, int expected_height)
{
    if (filename == nullptr || rgb565_data == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    std::string path = build_path(filename);

    ESP_LOGI(TAG, "Reading BMP to RGB565: %s", path.c_str());
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path.c_str(), errno, strerror(errno));
        return ESP_FAIL;
    }

    // Read and validate BMP file header
    BmpFileHeader file_header;
    if (fread(&file_header, sizeof(file_header), 1, f) != 1) {
        ESP_LOGE(TAG, "Failed to read BMP file header");
        fclose(f);
        return ESP_FAIL;
    }

    if (file_header.type != 0x4D42) {  // "BM"
        ESP_LOGE(TAG, "Invalid BMP magic: 0x%04X", file_header.type);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    // Read info header
    BmpInfoHeader info_header;
    if (fread(&info_header, sizeof(info_header), 1, f) != 1) {
        ESP_LOGE(TAG, "Failed to read BMP info header");
        fclose(f);
        return ESP_FAIL;
    }

    // Validate dimensions (height can be negative for top-down)
    int width = info_header.width;
    int height = (info_header.height < 0) ? -info_header.height : info_header.height;
    bool top_down = (info_header.height < 0);

    if (width != expected_width || height != expected_height) {
        ESP_LOGE(TAG, "BMP dimensions mismatch: expected %dx%d, got %dx%d",
                 expected_width, expected_height, width, height);
        fclose(f);
        return ESP_ERR_INVALID_SIZE;
    }

    if (info_header.bits != 24) {
        ESP_LOGE(TAG, "BMP is not 24-bit RGB: %d bits", info_header.bits);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    // Seek to pixel data
    if (fseek(f, file_header.offset, SEEK_SET) != 0) {
        ESP_LOGE(TAG, "Failed to seek to pixel data");
        fclose(f);
        return ESP_FAIL;
    }

    // Calculate row padding (BMP rows are 4-byte aligned)
    int row_size = width * 3;  // 24-bit = 3 bytes per pixel
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;

    // Read pixel data and convert BGR to RGB565
    uint8_t *row_buffer = new uint8_t[padded_row_size];
    if (row_buffer == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate row buffer");
        fclose(f);
        return ESP_ERR_NO_MEM;
    }

    // Output as uint16_t for RGB565 (2 bytes per pixel)
    uint16_t *rgb565_out = reinterpret_cast<uint16_t*>(rgb565_data);

    for (int y = 0; y < height; y++) {
        if (fread(row_buffer, padded_row_size, 1, f) != 1) {
            ESP_LOGE(TAG, "Failed to read row %d", y);
            delete[] row_buffer;
            fclose(f);
            return ESP_FAIL;
        }

        // Handle top-down vs bottom-up BMP format
        int dst_y = top_down ? y : (height - 1 - y);

        // Convert BGR (24-bit) to RGB565 (16-bit, little-endian)
        for (int x = 0; x < width; x++) {
            uint8_t b = row_buffer[x * 3 + 0];
            uint8_t g = row_buffer[x * 3 + 1];
            uint8_t r = row_buffer[x * 3 + 2];
            
            // RGB565 format: RRRRRGGGGGGBBBBB
            // R: 5 bits (bits 15-11), G: 6 bits (bits 10-5), B: 5 bits (bits 4-0)
            uint16_t rgb565 = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
            
            // Store in little-endian (native byte order on most systems)
            rgb565_out[dst_y * width + x] = rgb565;
        }
    }

    delete[] row_buffer;
    fclose(f);

    ESP_LOGI(TAG, "Read BMP to RGB565: %s (%dx%d)", filename, width, height);
    return ESP_OK;
}

bool file_io_file_exists(const char *filename)
{
    std::string path = build_path(filename);
    struct stat st;
    return (stat(path.c_str(), &st) == 0);
}

} // extern "C"
