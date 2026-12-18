/**
 * @file esp_err.h
 * @brief ESP-IDF error code compatibility layer for local testing
 */

#ifndef ESP_ERR_H
#define ESP_ERR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t esp_err_t;

// Success and common error codes (mirroring ESP-IDF)
#define ESP_OK                  0       // Success
#define ESP_FAIL               -1       // Generic failure
#define ESP_ERR_NO_MEM         0x101    // Out of memory
#define ESP_ERR_INVALID_ARG    0x102    // Invalid argument
#define ESP_ERR_INVALID_STATE  0x103    // Invalid state
#define ESP_ERR_INVALID_SIZE   0x104    // Invalid size
#define ESP_ERR_NOT_FOUND      0x105    // Requested resource not found
#define ESP_ERR_NOT_SUPPORTED  0x106    // Operation not supported

/**
 * @brief Convert error code to string
 * 
 * @param code Error code
 * @return Human-readable error string
 */
static inline const char *esp_err_to_name(esp_err_t code)
{
    switch (code) {
        case ESP_OK:                return "ESP_OK";
        case ESP_FAIL:              return "ESP_FAIL";
        case ESP_ERR_NO_MEM:        return "ESP_ERR_NO_MEM";
        case ESP_ERR_INVALID_ARG:   return "ESP_ERR_INVALID_ARG";
        case ESP_ERR_INVALID_STATE: return "ESP_ERR_INVALID_STATE";
        case ESP_ERR_INVALID_SIZE:  return "ESP_ERR_INVALID_SIZE";
        case ESP_ERR_NOT_FOUND:     return "ESP_ERR_NOT_FOUND";
        case ESP_ERR_NOT_SUPPORTED: return "ESP_ERR_NOT_SUPPORTED";
        default:                    return "UNKNOWN_ERROR";
    }
}

#ifdef __cplusplus
}
#endif

#endif // ESP_ERR_H
