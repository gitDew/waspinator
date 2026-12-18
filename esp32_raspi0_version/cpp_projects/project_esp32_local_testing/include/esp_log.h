/**
 * @file esp_log.h
 * @brief ESP-IDF logging compatibility layer for local testing
 */

#ifndef ESP_LOG_H
#define ESP_LOG_H

#include <cstdio>
#include <cstdarg>

#ifdef __cplusplus
extern "C" {
#endif

// Log levels
typedef enum {
    ESP_LOG_NONE,
    ESP_LOG_ERROR,
    ESP_LOG_WARN,
    ESP_LOG_INFO,
    ESP_LOG_DEBUG,
    ESP_LOG_VERBOSE
} esp_log_level_t;

// Current log level (can be changed at runtime)
#ifndef LOG_LOCAL_LEVEL
#define LOG_LOCAL_LEVEL ESP_LOG_INFO
#endif

// Color codes for terminal output
#define LOG_COLOR_BLACK   "30"
#define LOG_COLOR_RED     "31"
#define LOG_COLOR_GREEN   "32"
#define LOG_COLOR_YELLOW  "33"
#define LOG_COLOR_BLUE    "34"
#define LOG_COLOR_PURPLE  "35"
#define LOG_COLOR_CYAN    "36"
#define LOG_COLOR_WHITE   "37"

#define LOG_COLOR(COLOR)  "\033[0;" COLOR "m"
#define LOG_BOLD(COLOR)   "\033[1;" COLOR "m"
#define LOG_RESET_COLOR   "\033[0m"

#define LOG_COLOR_E       LOG_COLOR(LOG_COLOR_RED)
#define LOG_COLOR_W       LOG_COLOR(LOG_COLOR_YELLOW)
#define LOG_COLOR_I       LOG_COLOR(LOG_COLOR_GREEN)
#define LOG_COLOR_D       LOG_COLOR(LOG_COLOR_CYAN)
#define LOG_COLOR_V       LOG_COLOR(LOG_COLOR_WHITE)

// Log macros
#define ESP_LOGE(tag, format, ...) do { \
    if (LOG_LOCAL_LEVEL >= ESP_LOG_ERROR) { \
        std::fprintf(stderr, LOG_COLOR_E "E (%s): " format LOG_RESET_COLOR "\n", tag, ##__VA_ARGS__); \
    } \
} while(0)

#define ESP_LOGW(tag, format, ...) do { \
    if (LOG_LOCAL_LEVEL >= ESP_LOG_WARN) { \
        std::fprintf(stderr, LOG_COLOR_W "W (%s): " format LOG_RESET_COLOR "\n", tag, ##__VA_ARGS__); \
    } \
} while(0)

#define ESP_LOGI(tag, format, ...) do { \
    if (LOG_LOCAL_LEVEL >= ESP_LOG_INFO) { \
        std::printf(LOG_COLOR_I "I (%s): " format LOG_RESET_COLOR "\n", tag, ##__VA_ARGS__); \
    } \
} while(0)

#define ESP_LOGD(tag, format, ...) do { \
    if (LOG_LOCAL_LEVEL >= ESP_LOG_DEBUG) { \
        std::printf(LOG_COLOR_D "D (%s): " format LOG_RESET_COLOR "\n", tag, ##__VA_ARGS__); \
    } \
} while(0)

#define ESP_LOGV(tag, format, ...) do { \
    if (LOG_LOCAL_LEVEL >= ESP_LOG_VERBOSE) { \
        std::printf(LOG_COLOR_V "V (%s): " format LOG_RESET_COLOR "\n", tag, ##__VA_ARGS__); \
    } \
} while(0)

#ifdef __cplusplus
}
#endif

#endif // ESP_LOG_H
