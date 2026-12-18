/**
 * @file model_data.h
 * @brief MobileNetV2 INT8 model data for hornet classification
 * 
 * Model: mnetv2_best_int8_v16_128x128x3.tflite
 * Input: 128x128x3 RGB image (INT8 quantized)
 * Output: Classification scores
 */

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief The TFLite model data as a byte array
 */
extern const unsigned char hornet_model_data[];

/**
 * @brief Length of the model data in bytes
 */
extern const unsigned int hornet_model_data_len;

#ifdef __cplusplus
}
#endif

#endif // MODEL_DATA_H
