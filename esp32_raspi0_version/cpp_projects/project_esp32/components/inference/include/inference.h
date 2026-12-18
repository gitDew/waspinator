/**
 * @file inference.h
 * @brief TensorFlow Lite Micro inference wrapper for hornet classification
 * 
 * This module provides a simple interface to run MobileNetV2 inference
 * for classifying insects as velutina or other species.
 */

#ifndef INFERENCE_H
#define INFERENCE_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Classification result from inference
 */
typedef enum {
    HORNET_CLASS_UNKNOWN = -1,  /**< No valid classification */
    HORNET_CLASS_OTHER = 0,     /**< Other insect (not velutina) */
    HORNET_CLASS_VELUTINA = 1,  /**< Asian hornet (Vespa velutina) */
} hornet_class_t;

/**
 * @brief Full inference result
 */
typedef struct {
    hornet_class_t class_id;        /**< Detected class */
    float confidence;               /**< Confidence score (0.0 - 1.0) */
    float class_scores[2];          /**< Raw scores for each class */
    uint32_t inference_time_ms;     /**< Inference duration in ms */
} inference_result_t;

/**
 * @brief Initialize the TFLite Micro inference engine
 * 
 * Loads the model and allocates tensors. Must be called before run_inference().
 * 
 * @return ESP_OK on success, error code otherwise
 */
esp_err_t inference_init(void);

/**
 * @brief Run inference on an RGB image
 * 
 * The input image must be 128x128 RGB (128*128*3 = 49152 bytes).
 * The image data should be in RGB888 format.
 * 
 * @param rgb_image Pointer to 128x128 RGB image data
 * @param result Pointer to result structure to fill
 * @return ESP_OK on success
 */
esp_err_t inference_run(const uint8_t *rgb_image, inference_result_t *result);

/**
 * @brief Get the expected input image width
 * 
 * @return Input width (128)
 */
int inference_get_input_width(void);

/**
 * @brief Get the expected input image height
 * 
 * @return Input height (128)
 */
int inference_get_input_height(void);

/**
 * @brief Get the expected input channels
 * 
 * @return Input channels (3 for RGB)
 */
int inference_get_input_channels(void);

/**
 * @brief Deinitialize the inference engine and free resources
 */
void inference_deinit(void);

/**
 * @brief Get string name for a class ID
 * 
 * @param class_id The class to get name for
 * @return Human-readable class name
 */
const char *inference_class_name(hornet_class_t class_id);

#ifdef __cplusplus
}
#endif

#endif // INFERENCE_H
