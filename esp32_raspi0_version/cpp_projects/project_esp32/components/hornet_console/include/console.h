/**
 * @file console.h
 * @brief Command console for hornet detection system
 * 
 * Provides a unified command interface that can be used by both serial UART
 * and web-based consoles. The command handling is shared between both interfaces.
 */

#ifndef CONSOLE_H
#define CONSOLE_H

#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Version information structure
 */
typedef struct {
    const char *version;
} version_info_t;

/**
 * @brief Callback type for single inference command
 * 
 * @return 0 on success, non-zero on error
 */
typedef int (*console_inference_cb_t)(void);

/**
 * @brief Callback type for capture command
 * 
 * @return 0 on success, non-zero on error
 */
typedef int (*console_capture_cb_t)(void);

/**
 * @brief Callback type for reference capture command
 * 
 * @return 0 on success, non-zero on error
 */
typedef int (*console_reference_cb_t)(void);

/**
 * @brief Callback type for inference from image command
 * 
 * @param filename The BMP filename to load from SD card
 * @return 0 on success, non-zero on error
 */
typedef int (*console_ifromi_cb_t)(const char *filename);

/**
 * @brief Callback type for auto inference command
 * 
 * Runs inference in a continuous loop until device reset.
 * 
 * @return 0 on success (never returns in practice), non-zero on error
 */
typedef int (*console_auto_cb_t)(void);

/**
 * @brief Callback type for output from console commands
 * 
 * This callback is invoked whenever a command produces output.
 * Both serial and web console use this to receive command output.
 * 
 * @param output The output text
 * @param len Length of the output
 */
typedef void (*console_output_cb_t)(const char *output, size_t len);

/**
 * @brief Initialize the console command system
 * 
 * This initializes the command registry. It does NOT initialize any I/O.
 * 
 * @param version Version information to display
 * @param inference_cb Callback function for inference command (can be NULL)
 * @param capture_cb Callback function for capture command (can be NULL)
 * @param reference_cb Callback function for reference capture command (can be NULL)
 * @param auto_cb Callback function for auto inference command (can be NULL)
 * @return ESP_OK on success
 */
esp_err_t console_init(const version_info_t *version, console_inference_cb_t inference_cb, 
                       console_capture_cb_t capture_cb, console_reference_cb_t reference_cb,
                       console_auto_cb_t auto_cb);

/**
 * @brief Initialize serial UART for console I/O
 * 
 * Call this after console_init() to enable serial console.
 * 
 * @return ESP_OK on success
 */
esp_err_t console_serial_init(void);

/**
 * @brief Process serial console input (non-blocking)
 * 
 * Call this periodically from the main loop to handle incoming serial commands.
 */
void console_serial_process(void);

/**
 * @brief Execute a command string
 * 
 * This is the shared command execution function used by both serial and web consoles.
 * 
 * @param command The command string to execute
 * @param response_buf Buffer to store the command output
 * @param response_buf_len Size of the response buffer
 * @return Length of response written, or negative on error
 */
int console_execute_command(const char *command, char *response_buf, size_t response_buf_len);

/**
 * @brief Register an output callback
 * 
 * Register a callback to receive all console output. Multiple callbacks can be registered.
 * Use this to send output to additional destinations (e.g., web console).
 * 
 * @param callback The output callback function
 * @return ESP_OK on success
 */
esp_err_t console_register_output_callback(console_output_cb_t callback);

/**
 * @brief Print a message to all console outputs
 * 
 * This sends output to both serial and any registered callbacks (e.g., web console).
 * 
 * @param format Printf-style format string
 * @param ... Arguments
 */
void console_printf(const char *format, ...) __attribute__((format(printf, 1, 2)));

/**
 * @brief Get the startup banner string
 * 
 * @param buffer Buffer to store the banner
 * @param len Size of the buffer
 * @return Length of banner written
 */
int console_get_banner(char *buffer, size_t len);

/**
 * @brief Deinitialize the console
 */
void console_deinit(void);

/**
 * @brief Check if debug mode is enabled
 * 
 * @return true if debug mode is enabled, false otherwise
 */
bool console_is_debug_enabled(void);

#ifdef __cplusplus
}
#endif

#endif // CONSOLE_H
