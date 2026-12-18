/**
 * @file console.cpp
 * @brief Unified command console implementation
 * 
 * This module provides command handling that is shared between serial and web consoles.
 */

#include "console.h"
#include <cstring>
#include <cstdarg>
#include <cstdio>

#include "esp_log.h"
#include "esp_console.h"
#include "driver/uart.h"
#include "sdkconfig.h"

static const char *TAG = "console";

// Configuration defaults
#ifndef CONFIG_HORNET_CONSOLE_UART_NUM
#define CONFIG_HORNET_CONSOLE_UART_NUM 0
#endif

#ifndef CONFIG_HORNET_CONSOLE_BAUD_RATE
#define CONFIG_HORNET_CONSOLE_BAUD_RATE 115200
#endif

// Command buffer for serial console
constexpr int CMD_BUFFER_SIZE = 256;
static char s_cmd_buffer[CMD_BUFFER_SIZE];
static int s_cmd_index = 0;

// Response buffer for command output capture
constexpr int RESPONSE_BUFFER_SIZE = 2048;
static char s_response_buffer[RESPONSE_BUFFER_SIZE];
static int s_response_index = 0;
static bool s_capturing_output = false;

// Version info
static version_info_t s_version{};

// Inference callback
static console_inference_cb_t s_inference_cb = nullptr;

// Capture callback
static console_capture_cb_t s_capture_cb = nullptr;

// Reference callback
static console_reference_cb_t s_reference_cb = nullptr;

// Auto inference callback
static console_auto_cb_t s_auto_cb = nullptr;

// Output callbacks
constexpr int MAX_OUTPUT_CALLBACKS = 4;
static console_output_cb_t s_output_callbacks[MAX_OUTPUT_CALLBACKS] = {nullptr};
static int s_num_output_callbacks = 0;

// Serial initialized flag
static bool s_serial_initialized = false;

// Debug mode flag
static bool s_debug_enabled = false;

// Forward declarations
static int cmd_version(int argc, char **argv);
static int cmd_help(int argc, char **argv);
static int cmd_inference(int argc, char **argv);
static int cmd_capture(int argc, char **argv);
static int cmd_auto(int argc, char **argv);
static int cmd_debug(int argc, char **argv);

/**
 * @brief Internal printf that captures output when needed
 */
static void internal_printf(const char *format, ...)
{
    char buffer[512];
    va_list args;
    va_start(args, format);
    int len = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    
    if (len > 0) {
        // Capture to response buffer if capturing
        if (s_capturing_output && s_response_index + len < RESPONSE_BUFFER_SIZE - 1) {
            std::memcpy(s_response_buffer + s_response_index, buffer, len);
            s_response_index += len;
            s_response_buffer[s_response_index] = '\0';
        }
        
        // Always output to serial
        if (s_serial_initialized) {
            std::printf("%s", buffer);
            std::fflush(stdout);
        }
        
        // Send to all registered output callbacks
        for (int i = 0; i < s_num_output_callbacks; i++) {
            if (s_output_callbacks[i]) {
                s_output_callbacks[i](buffer, len);
            }
        }
    }
}

namespace {

/**
 * @brief Create UART configuration
 */
uart_config_t create_uart_config(int baud_rate)
{
    uart_config_t config{};
    config.baud_rate = baud_rate;
    config.data_bits = UART_DATA_8_BITS;
    config.parity = UART_PARITY_DISABLE;
    config.stop_bits = UART_STOP_BITS_1;
    config.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    config.source_clk = UART_SCLK_DEFAULT;
    return config;
}

/**
 * @brief Create console configuration
 */
esp_console_config_t create_console_config()
{
    esp_console_config_t config{};
    config.max_cmdline_args = 8;
    config.max_cmdline_length = 256;
    return config;
}

/**
 * @brief Create console command
 */
esp_console_cmd_t create_console_cmd(const char *command, const char *help, 
                                      esp_console_cmd_func_t func)
{
    esp_console_cmd_t cmd{};
    cmd.command = command;
    cmd.help = help;
    cmd.hint = nullptr;
    cmd.func = func;
    return cmd;
}

} // anonymous namespace

extern "C" {

esp_err_t console_init(const version_info_t *version, console_inference_cb_t inference_cb, 
                       console_capture_cb_t capture_cb, console_reference_cb_t reference_cb, console_auto_cb_t auto_cb)
{
    if (version != nullptr) {
        std::memcpy(&s_version, version, sizeof(version_info_t));
    }
    
    s_inference_cb = inference_cb;
    s_capture_cb = capture_cb;
    s_reference_cb = reference_cb;
    s_auto_cb = auto_cb;

    // Initialize console command registry
    auto console_config = create_console_config();
    ESP_ERROR_CHECK(esp_console_init(&console_config));

    // Register commands
    auto version_cmd = create_console_cmd("version", "Display software version", &cmd_version);
    ESP_ERROR_CHECK(esp_console_cmd_register(&version_cmd));

    auto help_cmd = create_console_cmd("help", "Display available commands", &cmd_help);
    ESP_ERROR_CHECK(esp_console_cmd_register(&help_cmd));

    auto inference_cmd = create_console_cmd("inference", "Run single inference on camera image", &cmd_inference);
    ESP_ERROR_CHECK(esp_console_cmd_register(&inference_cmd));

    auto capture_cmd = create_console_cmd("capture", "Capture image and save 600x600 crop to SD card", &cmd_capture);
    ESP_ERROR_CHECK(esp_console_cmd_register(&capture_cmd));

    auto auto_cmd = create_console_cmd("auto", "Run continuous inference loop (press any key to stop)", &cmd_auto);
    ESP_ERROR_CHECK(esp_console_cmd_register(&auto_cmd));

    auto debug_cmd = create_console_cmd("debug", "Enable/disable debug mode (debug 0|1)", &cmd_debug);
    ESP_ERROR_CHECK(esp_console_cmd_register(&debug_cmd));

    ESP_LOGI(TAG, "Console command system initialized");

    return ESP_OK;
}

esp_err_t console_serial_init(void)
{
    // Configure UART
    auto uart_config = create_uart_config(CONFIG_HORNET_CONSOLE_BAUD_RATE);
    
    ESP_ERROR_CHECK(uart_driver_install(static_cast<uart_port_t>(CONFIG_HORNET_CONSOLE_UART_NUM), 
                                         256, 0, 0, nullptr, 0));
    ESP_ERROR_CHECK(uart_param_config(static_cast<uart_port_t>(CONFIG_HORNET_CONSOLE_UART_NUM), &uart_config));

    s_serial_initialized = true;

    ESP_LOGI(TAG, "Serial console initialized on UART%d at %d baud",
             CONFIG_HORNET_CONSOLE_UART_NUM, CONFIG_HORNET_CONSOLE_BAUD_RATE);

    // Print startup banner
    std::printf("\n");
    std::printf("=====================================\n");
    std::printf("  HORNET ESP32 Detection System\n");
    std::printf("  Version: %s\n", s_version.version);
    std::printf("=====================================\n");
    std::printf("Type 'help' for available commands\n\n");
    std::printf("> ");
    std::fflush(stdout);

    return ESP_OK;
}

void console_serial_process()
{
    if (!s_serial_initialized) {
        return;
    }

    // Non-blocking read from UART
    uint8_t ch;
    int len = uart_read_bytes(static_cast<uart_port_t>(CONFIG_HORNET_CONSOLE_UART_NUM), &ch, 1, 0);
    
    if (len > 0) {
        if (ch == '\r' || ch == '\n') {
            // Command complete
            if (s_cmd_index > 0) {
                s_cmd_buffer[s_cmd_index] = '\0';
                std::printf("\n");
                
                // Execute command
                char response[RESPONSE_BUFFER_SIZE];
                int ret = console_execute_command(s_cmd_buffer, response, sizeof(response));
                
                // Output is already printed by internal_printf during execution
                (void)ret; // Suppress unused warning
                
                s_cmd_index = 0;
                std::printf("> ");
                std::fflush(stdout);
            }
        } else if (ch == 0x7F || ch == '\b') {
            // Backspace
            if (s_cmd_index > 0) {
                s_cmd_index--;
                std::printf("\b \b");
                std::fflush(stdout);
            }
        } else if (s_cmd_index < CMD_BUFFER_SIZE - 1 && ch >= 32 && ch < 127) {
            // Regular character
            s_cmd_buffer[s_cmd_index++] = static_cast<char>(ch);
            std::printf("%c", ch);
            std::fflush(stdout);
        }
    }
}

int console_execute_command(const char *command, char *response_buf, size_t response_buf_len)
{
    if (!command || !response_buf || response_buf_len == 0) {
        return -1;
    }

    // Start capturing output
    s_capturing_output = true;
    s_response_index = 0;
    s_response_buffer[0] = '\0';

    // Execute command using ESP console framework
    int ret;
    esp_err_t err = esp_console_run(command, &ret);
    
    if (err == ESP_ERR_NOT_FOUND) {
        internal_printf("Unknown command: %s\n", command);
    } else if (err == ESP_ERR_INVALID_ARG) {
        internal_printf("Invalid arguments\n");
    } else if (err != ESP_OK) {
        internal_printf("Command error: %s\n", esp_err_to_name(err));
    }

    // Stop capturing and copy to output buffer
    s_capturing_output = false;
    
    int output_len = s_response_index;
    if (output_len > 0) {
        int copy_len = (output_len < (int)response_buf_len - 1) ? output_len : (int)response_buf_len - 1;
        std::memcpy(response_buf, s_response_buffer, copy_len);
        response_buf[copy_len] = '\0';
        return copy_len;
    }
    
    response_buf[0] = '\0';
    return 0;
}

esp_err_t console_register_output_callback(console_output_cb_t callback)
{
    if (!callback) {
        return ESP_ERR_INVALID_ARG;
    }
    
    if (s_num_output_callbacks >= MAX_OUTPUT_CALLBACKS) {
        return ESP_ERR_NO_MEM;
    }
    
    s_output_callbacks[s_num_output_callbacks++] = callback;
    ESP_LOGI(TAG, "Output callback registered (%d total)", s_num_output_callbacks);
    return ESP_OK;
}

void console_printf(const char *format, ...)
{
    char buffer[512];
    va_list args;
    va_start(args, format);
    int len = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    
    if (len > 0) {
        // Capture to response buffer if capturing
        if (s_capturing_output && s_response_index + len < RESPONSE_BUFFER_SIZE - 1) {
            std::memcpy(s_response_buffer + s_response_index, buffer, len);
            s_response_index += len;
            s_response_buffer[s_response_index] = '\0';
        }
        
        // Output to serial
        if (s_serial_initialized) {
            std::printf("%s", buffer);
            std::fflush(stdout);
        }
        
        // Send to all registered output callbacks
        for (int i = 0; i < s_num_output_callbacks; i++) {
            if (s_output_callbacks[i]) {
                s_output_callbacks[i](buffer, len);
            }
        }
    }
}

int console_get_banner(char *buffer, size_t len)
{
    return snprintf(buffer, len,
        "=====================================\n"
        "  HORNET ESP32 Detection System\n"
        "  Version: %s\n"
        "=====================================\n"
        "Type 'help' for available commands\n\n",
        s_version.version);
}

void console_deinit()
{
    esp_console_deinit();
    if (s_serial_initialized) {
        uart_driver_delete(static_cast<uart_port_t>(CONFIG_HORNET_CONSOLE_UART_NUM));
        s_serial_initialized = false;
    }
    s_num_output_callbacks = 0;
    ESP_LOGI(TAG, "Console deinitialized");
}

bool console_is_debug_enabled(void)
{
    return s_debug_enabled;
}

} // extern "C"

// Command handlers

static int cmd_version(int argc, char **argv)
{
    internal_printf("HORNET ESP32 Detection System\n");
    internal_printf("Version: %s\n", s_version.version);
    internal_printf("IDF version: %s\n", esp_get_idf_version());
    return 0;
}

static int cmd_help(int argc, char **argv)
{
    internal_printf("Available commands:\n");
    internal_printf("  version        - Display software version\n");
    internal_printf("  inference      - Capture image and run single inference\n");
    internal_printf("  capture        - Capture image and save 600x600 crop to SD card\n");
    internal_printf("  ifromi <file>  - Run inference from BMP image file (800x600)\n");
    internal_printf("  auto           - Run continuous inference loop (press any key to stop)\n");
    internal_printf("  debug 0|1      - Disable/enable debug mode (saves ROI images)\n");
    internal_printf("  help           - Display this help message\n");
    return 0;
}

static int cmd_inference(int argc, char **argv)
{
    if (s_inference_cb == nullptr) {
        internal_printf("Error: Inference callback not registered\n");
        return -1;
    }
    
    internal_printf("Capturing image and running inference...\n");
    int ret = s_inference_cb();
    if (ret != 0) {
        internal_printf("Inference failed with error %d\n", ret);
    }
    return ret;
}

static int cmd_capture(int argc, char **argv)
{
    if (s_capture_cb == nullptr) {
        internal_printf("Error: Capture callback not registered\n");
        return -1;
    }
    
    internal_printf("Capturing image...\n");
    int ret = s_capture_cb();
    if (ret != 0) {
        internal_printf("Capture failed with error %d\n", ret);
    }
    return ret;
}

static int cmd_auto(int argc, char **argv)
{
    if (s_auto_cb == nullptr) {
        internal_printf("Error: Auto inference callback not registered\n");
        return -1;
    }
    
    internal_printf("Starting continuous inference loop (runs forever)...\n");
    int ret = s_auto_cb();
    // Note: This should never return in normal operation
    if (ret != 0) {
        internal_printf("Auto inference failed with error %d\n", ret);
    }
    return ret;
}

static int cmd_debug(int argc, char **argv)
{
    if (argc < 2) {
        internal_printf("Debug mode is currently: %s\n", s_debug_enabled ? "enabled" : "disabled");
        internal_printf("Usage: debug 0|1\n");
        return 0;
    }
    
    int value = atoi(argv[1]);
    s_debug_enabled = (value != 0);
    internal_printf("Debug mode %s\n", s_debug_enabled ? "enabled" : "disabled");
    return 0;
}
