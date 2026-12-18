/**
 * @file sdcard.cpp
 * @brief SD card implementation for hornet detection system
 * 
 * Note: ESP32 (classic) doesn't have hardware JPEG encoder.
 * This implementation saves images as BMP format instead of JPEG.
 */

#include "sdcard.h"
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>

#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "esp_heap_caps.h"
#include "driver/gpio.h"
#include "sdkconfig.h"

#include "driver/sdmmc_host.h"
#include "sdmmc_cmd.h"

// GPIO13 is D3 on ESP32-CAM - needs manual pull-up for some clone boards
#define GPIO_SDCARD_D3 GPIO_NUM_13

static const char *TAG = "sdcard";

// Mount point
#define CONFIG_HORNET_SDCARD_MOUNT_POINT "/sdcard"

static bool s_card_mounted = false;
static sdmmc_card_t *s_card = nullptr;

// BMP file header structures (packed)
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
};
#pragma pack(pop)

namespace {

/**
 * @brief Create VFS FAT mount configuration
 */
esp_vfs_fat_sdmmc_mount_config_t create_mount_config()
{
    esp_vfs_fat_sdmmc_mount_config_t config{};
    config.format_if_mount_failed = false;
    config.max_files = 12;  // Increased for web server + logging
    config.allocation_unit_size = 0;  // 0 = auto-select based on card
    config.disk_status_check_enable = false;
    return config;
}

/**
 * @brief Create SDMMC slot configuration
 */
sdmmc_slot_config_t create_sdmmc_slot_config()
{
    sdmmc_slot_config_t config = SDMMC_SLOT_CONFIG_DEFAULT();
    config.width = 1;  // 1-bit mode
    
    #ifdef CONFIG_HORNET_SDMMC_CMD_GPIO
    config.cmd = static_cast<gpio_num_t>(CONFIG_HORNET_SDMMC_CMD_GPIO);
    #endif
    #ifdef CONFIG_HORNET_SDMMC_CLK_GPIO
    config.clk = static_cast<gpio_num_t>(CONFIG_HORNET_SDMMC_CLK_GPIO);
    #endif
    #ifdef CONFIG_HORNET_SDMMC_D0_GPIO
    config.d0 = static_cast<gpio_num_t>(CONFIG_HORNET_SDMMC_D0_GPIO);
    #endif
    
    config.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    return config;
}

} // anonymous namespace

extern "C" {

esp_err_t sdcard_init()
{
    if (s_card_mounted) {
        ESP_LOGW(TAG, "SD card already mounted");
        return ESP_OK;
    }

    ESP_LOGI(TAG, "Initializing SD card...");

    esp_err_t ret;
    auto mount_config = create_mount_config();

    ESP_LOGI(TAG, "Using SDMMC 1-bit mode");
    
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.flags = SDMMC_HOST_FLAG_1BIT;  // 1-bit mode
    host.max_freq_khz = SDMMC_FREQ_HIGHSPEED;  // Use high speed mode
    
    auto slot_config = create_sdmmc_slot_config();
    
    // CRITICAL FIX for ESP32-CAM clone boards:
    // The internal pull-up for GPIO13 (D3) is not set by SDMMC_SLOT_FLAG_INTERNAL_PULLUP.
    // This causes SD card initialization failures on some boards.
    // Manually enable pull-up on GPIO13.
    gpio_set_pull_mode(GPIO_SDCARD_D3, GPIO_PULLUP_ONLY);
    ESP_LOGI(TAG, "Enabled pull-up on GPIO13 (D3) for SD card compatibility");
    
    ret = esp_vfs_fat_sdmmc_mount(CONFIG_HORNET_SDCARD_MOUNT_POINT, &host, &slot_config,
                                   &mount_config, &s_card);

    if (ret != ESP_OK) {
        if (ret == ESP_FAIL) {
            ESP_LOGE(TAG, "Failed to mount filesystem");
        } else {
            ESP_LOGE(TAG, "Failed to initialize card: %s", esp_err_to_name(ret));
        }
        return ret;
    }

    s_card_mounted = true;
    
    // Print card info
    ESP_LOGI(TAG, "SD card mounted at %s", CONFIG_HORNET_SDCARD_MOUNT_POINT);
    ESP_LOGI(TAG, "Card name: %s", s_card->cid.name);
    ESP_LOGI(TAG, "Card capacity: %lluMB", 
             (static_cast<uint64_t>(s_card->csd.capacity) * s_card->csd.sector_size) / (1024 * 1024));

    // Check if VFS is properly registered by stat'ing the mount point
    struct stat st;
    if (stat(CONFIG_HORNET_SDCARD_MOUNT_POINT, &st) != 0) {
        ESP_LOGE(TAG, "stat() on mount point failed: errno=%d (%s)", errno, strerror(errno));
    } else {
        ESP_LOGI(TAG, "Mount point stat OK - is_dir=%d", S_ISDIR(st.st_mode));
    }

    // List root directory to verify mount
    DIR *dir = opendir(CONFIG_HORNET_SDCARD_MOUNT_POINT);
    if (dir) {
        ESP_LOGI(TAG, "SD card root directory contents:");
        struct dirent *entry;
        int count = 0;
        while ((entry = readdir(dir)) != nullptr && count < 10) {
            ESP_LOGI(TAG, "  - %s (type=%d)", entry->d_name, entry->d_type);
            count++;
        }
        if (count == 0) {
            ESP_LOGI(TAG, "  (empty)");
        }
        closedir(dir);
    } else {
        ESP_LOGE(TAG, "Failed to open root directory: errno=%d (%s)", errno, strerror(errno));
    }

    // Test write using low-level open() instead of fopen()
    char test_path[64];
    snprintf(test_path, sizeof(test_path), "%s/test.txt", CONFIG_HORNET_SDCARD_MOUNT_POINT);
    ESP_LOGI(TAG, "Testing write to: %s", test_path);
    
    // Try with open() syscall
    int fd = open(test_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        ESP_LOGE(TAG, "open() failed: errno=%d (%s)", errno, strerror(errno));
        
        // Also try fopen as fallback
        FILE *test_file = fopen(test_path, "w");
        if (test_file == nullptr) {
            ESP_LOGE(TAG, "fopen() also failed: errno=%d (%s)", errno, strerror(errno));
        } else {
            ESP_LOGI(TAG, "fopen() succeeded but open() failed - strange!");
            fclose(test_file);
            remove(test_path);
        }
    } else {
        const char *msg = "ESP32 Test OK\n";
        write(fd, msg, strlen(msg));
        close(fd);
        ESP_LOGI(TAG, "SD card write test PASSED");
        remove(test_path);
    }

    return ESP_OK;
}

bool sdcard_is_mounted()
{
    return s_card_mounted;
}

const char *sdcard_get_mount_point()
{
    return CONFIG_HORNET_SDCARD_MOUNT_POINT;
}

esp_err_t sdcard_write_jpeg(const char *filename, const uint8_t *data, size_t size)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || data == nullptr || size == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[128];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s", path);
        return ESP_FAIL;
    }

    size_t written = fwrite(data, 1, size, f);
    fclose(f);

    if (written != size) {
        ESP_LOGE(TAG, "Write error: wrote %zu of %zu bytes", written, size);
        return ESP_FAIL;
    }

    ESP_LOGD(TAG, "Wrote %zu bytes to %s", size, path);
    return ESP_OK;
}

esp_err_t sdcard_write_text(const char *filename, const char *text)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    char path[128];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    FILE *f = fopen(path, "w");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
        return ESP_FAIL;
    }

    fputs(text, f);
    fclose(f);

    ESP_LOGD(TAG, "Wrote text file: %s", filename);
    return ESP_OK;
}

esp_err_t sdcard_write_rgb_bmp(const char *filename, const uint8_t *rgb_data,
                                int width, int height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || rgb_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Opening file for write: %s", path);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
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

    ESP_LOGI(TAG, "Saved BMP: %s (%dx%d, %u bytes)", 
             filename, width, height, file_size);
    return ESP_OK;
}

esp_err_t sdcard_write_rgb565_bmp_cropped(const char *filename, 
                                           const uint8_t *rgb565_data,
                                           int src_width, int src_height,
                                           int crop_x, int crop_y,
                                           int crop_width, int crop_height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || rgb565_data == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Validate crop region
    if (crop_x < 0 || crop_y < 0 || crop_width <= 0 || crop_height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }
    if (crop_x + crop_width > src_width || crop_y + crop_height > src_height) {
        ESP_LOGE(TAG, "Crop region exceeds source image bounds");
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Opening cropped file for write: %s", path);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
        return ESP_FAIL;
    }

    // BMP row padding (rows must be multiple of 4 bytes)
    int row_size = crop_width * 3;
    int padding = (4 - (row_size % 4)) % 4;
    int padded_row_size = row_size + padding;
    
    // Prepare headers
    uint32_t data_offset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);
    uint32_t file_size = data_offset + padded_row_size * crop_height;
    
    BmpFileHeader file_header(file_size, data_offset);
    BmpInfoHeader info_header(crop_width, crop_height, padded_row_size * crop_height);

    // Write headers
    fwrite(&file_header, sizeof(file_header), 1, f);
    fwrite(&info_header, sizeof(info_header), 1, f);

    // Write pixel data row by row
    // Convert RGB565 to BGR (BMP format) during write
    const uint16_t *src16 = reinterpret_cast<const uint16_t*>(rgb565_data);
    uint8_t pad_bytes[3] = {0, 0, 0};
    uint8_t bgr[3];
    
    // Note: ESP32 camera outputs RGB565 in big-endian byte order
    for (int y = 0; y < crop_height; y++) {
        for (int x = 0; x < crop_width; x++) {
            int src_idx = (crop_y + y) * src_width + (crop_x + x);
            uint16_t pixel = src16[src_idx];
            
            // Swap bytes (big-endian to little-endian)
            pixel = (pixel >> 8) | (pixel << 8);
            
            // Extract RGB from RGB565 and convert to BGR
            uint8_t r = ((pixel >> 11) & 0x1F) << 3;
            uint8_t g = ((pixel >> 5) & 0x3F) << 2;
            uint8_t b = (pixel & 0x1F) << 3;
            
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

    ESP_LOGI(TAG, "Saved cropped BMP: %s (%dx%d from %dx%d, %u bytes)", 
             filename, crop_width, crop_height, src_width, src_height, file_size);
    return ESP_OK;
}

esp_err_t sdcard_write_gray_bmp(const char *filename, const uint8_t *gray_data,
                                 int width, int height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || gray_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Opening grayscale BMP for write: %s", path);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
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

esp_err_t sdcard_write_rgb565_bmp(const char *filename, const uint8_t *rgb565_data,
                                   int width, int height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || rgb565_data == nullptr || width <= 0 || height <= 0) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Opening RGB565 BMP for write: %s", path);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
        return ESP_FAIL;
    }

    // BMP row padding (rows must be multiple of 4 bytes)
    int row_size = width * 3;  // 24-bit output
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

    // Write pixel data row by row
    // Convert RGB565 to BGR (BMP format) during write
    // Note: RGB565 from JPEG decoder is in native byte order (little-endian on ESP32)
    const uint16_t *src16 = reinterpret_cast<const uint16_t*>(rgb565_data);
    uint8_t pad_bytes[3] = {0, 0, 0};
    uint8_t bgr[3];
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int src_idx = y * width + x;
            uint16_t pixel = src16[src_idx];
            
            // RGB565 from JPEG decoder is in native byte order (no swap needed)
            // RGB565 format: RRRRRGGGGGGBBBBB
            uint8_t r = ((pixel >> 11) & 0x1F) << 3;
            uint8_t g = ((pixel >> 5) & 0x3F) << 2;
            uint8_t b = (pixel & 0x1F) << 3;
            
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

    ESP_LOGI(TAG, "Saved RGB565->BMP: %s (%dx%d, %u bytes)", 
             filename, width, height, file_size);
    return ESP_OK;
}

bool sdcard_file_exists(const char *filename)
{
    if (!s_card_mounted || filename == nullptr) {
        return false;
    }

    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    struct stat st;
    return (stat(path, &st) == 0);
}

esp_err_t sdcard_read_gray_bmp(const char *filename, uint8_t *gray_data,
                                int expected_width, int expected_height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || gray_data == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Reading grayscale BMP: %s", path);
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
        return ESP_FAIL;
    }

    // Read and validate BMP file header (raw bytes, no constructor)
    struct {
        uint16_t type;
        uint32_t size;
        uint16_t reserved1;
        uint16_t reserved2;
        uint32_t offset;
    } __attribute__((packed)) file_header;
    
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

    // Read info header (raw bytes, no constructor)
    struct {
        uint32_t size;
        int32_t width;
        int32_t height;
        uint16_t planes;
        uint16_t bits;
        uint32_t compression;
        uint32_t imagesize;
        int32_t xresolution;
        int32_t yresolution;
        uint32_t ncolors;
        uint32_t importantcolors;
    } __attribute__((packed)) info_header;
    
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
    uint8_t *row_buffer = static_cast<uint8_t*>(malloc(padded_row_size));
    if (row_buffer == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate row buffer");
        fclose(f);
        return ESP_ERR_NO_MEM;
    }

    for (int y = 0; y < height; y++) {
        if (fread(row_buffer, padded_row_size, 1, f) != 1) {
            ESP_LOGE(TAG, "Failed to read row %d", y);
            free(row_buffer);
            fclose(f);
            return ESP_FAIL;
        }

        // Copy to output buffer (handle top-down vs bottom-up)
        int dst_y = top_down ? y : (height - 1 - y);
        std::memcpy(&gray_data[dst_y * width], row_buffer, width);
    }

    free(row_buffer);
    fclose(f);

    ESP_LOGI(TAG, "Read grayscale BMP: %s (%dx%d)", filename, width, height);
    return ESP_OK;
}

esp_err_t sdcard_read_rgb_bmp(const char *filename, uint8_t *rgb565_data,
                               int expected_width, int expected_height)
{
    if (!s_card_mounted) {
        ESP_LOGE(TAG, "SD card not mounted");
        return ESP_ERR_INVALID_STATE;
    }

    if (filename == nullptr || rgb565_data == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Build full path
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_HORNET_SDCARD_MOUNT_POINT, filename);

    ESP_LOGI(TAG, "Reading RGB BMP: %s", path);
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        ESP_LOGE(TAG, "Failed to open file: %s (errno=%d: %s)", path, errno, strerror(errno));
        return ESP_FAIL;
    }

    // Read and validate BMP file header
    struct {
        uint16_t type;
        uint32_t size;
        uint16_t reserved1;
        uint16_t reserved2;
        uint32_t offset;
    } __attribute__((packed)) file_header;
    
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
    struct {
        uint32_t size;
        int32_t width;
        int32_t height;
        uint16_t planes;
        uint16_t bits;
        uint32_t compression;
        uint32_t imagesize;
        int32_t xresolution;
        int32_t yresolution;
        uint32_t ncolors;
        uint32_t importantcolors;
    } __attribute__((packed)) info_header;
    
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

    // Read pixel data and convert BGR24 to RGB565
    uint8_t *row_buffer = static_cast<uint8_t*>(malloc(padded_row_size));
    if (row_buffer == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate row buffer");
        fclose(f);
        return ESP_ERR_NO_MEM;
    }

    uint16_t *dst16 = reinterpret_cast<uint16_t*>(rgb565_data);

    for (int y = 0; y < height; y++) {
        if (fread(row_buffer, padded_row_size, 1, f) != 1) {
            ESP_LOGE(TAG, "Failed to read row %d", y);
            free(row_buffer);
            fclose(f);
            return ESP_FAIL;
        }

        // Handle top-down vs bottom-up BMP format
        int dst_y = top_down ? y : (height - 1 - y);

        // Convert BGR24 to RGB565
        for (int x = 0; x < width; x++) {
            uint8_t b = row_buffer[x * 3 + 0];
            uint8_t g = row_buffer[x * 3 + 1];
            uint8_t r = row_buffer[x * 3 + 2];
            
            // RGB565 format: RRRRRGGGGGGBBBBB
            uint16_t pixel = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
            dst16[dst_y * width + x] = pixel;
        }
    }

    free(row_buffer);
    fclose(f);

    ESP_LOGI(TAG, "Read RGB BMP to RGB565: %s (%dx%d)", filename, width, height);
    return ESP_OK;
}

esp_err_t sdcard_get_space(uint32_t *total_kb, uint32_t *free_kb)
{
    if (!s_card_mounted) {
        return ESP_ERR_INVALID_STATE;
    }

    if (total_kb == nullptr || free_kb == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    FATFS *fs;
    DWORD free_clusters;
    
    FRESULT res = f_getfree("0:", &free_clusters, &fs);
    if (res != FR_OK) {
        ESP_LOGE(TAG, "Failed to get free space: %d", res);
        return ESP_FAIL;
    }

    uint64_t total_sectors = (fs->n_fatent - 2) * fs->csize;
    uint64_t free_sectors = free_clusters * fs->csize;
    
    // Assuming 512 bytes per sector
    *total_kb = static_cast<uint32_t>(total_sectors * 512 / 1024);
    *free_kb = static_cast<uint32_t>(free_sectors * 512 / 1024);

    return ESP_OK;
}

void sdcard_deinit()
{
    if (s_card_mounted) {
        esp_vfs_fat_sdcard_unmount(CONFIG_HORNET_SDCARD_MOUNT_POINT, s_card);
        s_card = nullptr;
        s_card_mounted = false;
        ESP_LOGI(TAG, "SD card unmounted");
    }
}

} // extern "C"
