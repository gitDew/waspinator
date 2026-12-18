/**
 * @file inference.cpp
 * @brief Inference stub implementation for local testing
 * 
 * Provides stub implementations that do nothing - no TensorFlow dependency.
 */

#include <cstdint>
#include <cstring>

#include "esp_log.h"
#include "inference.h"

static const char *TAG = "inference";

static constexpr int INPUT_WIDTH = 128;
static constexpr int INPUT_HEIGHT = 128;
static constexpr int INPUT_CHANNELS = 3;

static bool s_initialized = false;

extern "C" {

esp_err_t inference_init(void)
{
    s_initialized = true;
    ESP_LOGI(TAG, "Inference stub initialized (no TensorFlow)");
    return ESP_OK;
}

esp_err_t inference_run(const uint8_t *rgb_image, inference_result_t *result)
{
    (void)rgb_image;  // Unused in stub
    
    if (!s_initialized) {
        ESP_LOGE(TAG, "Not initialized");
        return ESP_ERR_INVALID_STATE;
    }
    
    if (result == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }
    
    // Fill with dummy result
    std::memset(result, 0, sizeof(inference_result_t));
    result->class_id = HORNET_CLASS_UNKNOWN;
    result->confidence = 0.0f;
    result->class_scores[0] = 0.0f;
    result->class_scores[1] = 0.0f;
    result->inference_time_ms = 0;
    
    ESP_LOGI(TAG, "Inference stub called (no actual inference performed)");
    return ESP_OK;
}

int inference_get_input_width(void)
{
    return INPUT_WIDTH;
}

int inference_get_input_height(void)
{
    return INPUT_HEIGHT;
}

int inference_get_input_channels(void)
{
    return INPUT_CHANNELS;
}

void inference_deinit(void)
{
    s_initialized = false;
    ESP_LOGI(TAG, "Inference stub deinitialized");
}

const char *inference_class_name(hornet_class_t class_id)
{
    switch (class_id) {
        case HORNET_CLASS_VELUTINA: return "velutina";
        case HORNET_CLASS_OTHER:    return "other";
        case HORNET_CLASS_UNKNOWN:
        default:                    return "unknown";
    }
}

} // extern "C"
