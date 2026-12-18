/**
 * @file inference.cc
 * @brief TensorFlow Lite Micro inference implementation
 * 
 * Note: This file is C++ because TFLite Micro API requires C++
 */

#include "inference.h"
#include "model_data.h"

#include <cstring>
#include <cmath>

#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"

// TensorFlow Lite Micro headers
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "inference";

// Model input specifications
static const int INPUT_WIDTH = 128;
static const int INPUT_HEIGHT = 128;
static const int INPUT_CHANNELS = 3;
static const int INPUT_SIZE = INPUT_WIDTH * INPUT_HEIGHT * INPUT_CHANNELS;

// Tensor arena size - adjust based on model needs
// MobileNetV2 128x128x3 INT8 needs approximately 250-320KB
// Adding extra margin for internal TFLite allocations
static const int TENSOR_ARENA_SIZE = 350 * 1024;

// Static allocations
static uint8_t *tensor_arena = nullptr;
static const tflite::Model *model = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input_tensor = nullptr;
static TfLiteTensor *output_tensor = nullptr;
static bool initialized = false;

// Quantization parameters (will be read from model)
static float input_scale = 1.0f;
static int32_t input_zero_point = 0;
static float output_scale = 1.0f;
static int32_t output_zero_point = 0;

// Class names
static const char *CLASS_NAMES[] = {
    "other",
    "velutina"
};

extern "C" {

esp_err_t inference_init(void)
{
    if (initialized) {
        ESP_LOGW(TAG, "Already initialized");
        return ESP_OK;
    }

    ESP_LOGI(TAG, "Initializing TFLite Micro inference...");
    ESP_LOGI(TAG, "Model size: %u bytes", hornet_model_data_len);

    // Load the model
    model = tflite::GetModel(hornet_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version %lu doesn't match supported version %d",
                 model->version(), TFLITE_SCHEMA_VERSION);
        return ESP_ERR_INVALID_VERSION;
    }

    // Log available memory
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    ESP_LOGI(TAG, "Available memory - PSRAM: %u bytes, Internal: %u bytes", psram_free, internal_free);
    ESP_LOGI(TAG, "Tensor arena size needed: %d bytes", TENSOR_ARENA_SIZE);

    // Allocate tensor arena in PSRAM if available
    tensor_arena = (uint8_t *)heap_caps_malloc(TENSOR_ARENA_SIZE, 
                                                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (tensor_arena == nullptr) {
        ESP_LOGW(TAG, "PSRAM allocation failed (free=%u), trying internal RAM", psram_free);
        tensor_arena = (uint8_t *)malloc(TENSOR_ARENA_SIZE);
    } else {
        ESP_LOGI(TAG, "Tensor arena allocated in PSRAM");
    }
    
    if (tensor_arena == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate tensor arena (%d bytes)", TENSOR_ARENA_SIZE);
        return ESP_ERR_NO_MEM;
    }
    ESP_LOGI(TAG, "Tensor arena allocated: %d bytes", TENSOR_ARENA_SIZE);

    // Create op resolver with required operations for MobileNetV2
    static tflite::MicroMutableOpResolver<15> resolver;
    
    // Add operations used by MobileNetV2
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddReshape();
    resolver.AddSoftmax();
    resolver.AddAdd();
    resolver.AddMul();
    resolver.AddMean();
    resolver.AddPad();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddRelu6();
    resolver.AddFullyConnected();
    resolver.AddLogistic();

    // Create interpreter
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
    interpreter = &static_interpreter;

    // Allocate tensors
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() failed");
        free(tensor_arena);
        tensor_arena = nullptr;
        return ESP_FAIL;
    }

    // Get input and output tensors
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    if (input_tensor == nullptr || output_tensor == nullptr) {
        ESP_LOGE(TAG, "Failed to get input/output tensors");
        free(tensor_arena);
        tensor_arena = nullptr;
        return ESP_FAIL;
    }

    // Log tensor information
    ESP_LOGI(TAG, "Input tensor: dims=%d, shape=[%d,%d,%d,%d], type=%d",
             input_tensor->dims->size,
             input_tensor->dims->data[0],
             input_tensor->dims->data[1],
             input_tensor->dims->data[2],
             input_tensor->dims->data[3],
             input_tensor->type);
    
    ESP_LOGI(TAG, "Output tensor: dims=%d, size=%d, type=%d",
             output_tensor->dims->size,
             output_tensor->dims->data[output_tensor->dims->size - 1],
             output_tensor->type);

    // Get quantization parameters
    if (input_tensor->type == kTfLiteInt8 || input_tensor->type == kTfLiteUInt8) {
        input_scale = input_tensor->params.scale;
        input_zero_point = input_tensor->params.zero_point;
        ESP_LOGI(TAG, "Input quantization: scale=%f, zero_point=%d", 
                 input_scale, input_zero_point);
    }

    if (output_tensor->type == kTfLiteInt8 || output_tensor->type == kTfLiteUInt8) {
        output_scale = output_tensor->params.scale;
        output_zero_point = output_tensor->params.zero_point;
        ESP_LOGI(TAG, "Output quantization: scale=%f, zero_point=%d",
                 output_scale, output_zero_point);
    }

    initialized = true;
    ESP_LOGI(TAG, "Inference engine initialized successfully");
    return ESP_OK;
}

esp_err_t inference_run(const uint8_t *rgb_image, inference_result_t *result)
{
    if (!initialized) {
        ESP_LOGE(TAG, "Not initialized");
        return ESP_ERR_INVALID_STATE;
    }

    if (rgb_image == nullptr || result == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }

    // Initialize result
    memset(result, 0, sizeof(inference_result_t));
    result->class_id = HORNET_CLASS_UNKNOWN;

    int64_t start_time = esp_timer_get_time();

    // Copy, normalize, and quantize input data
    // MobileNetV2 expects input normalized to [-1, 1] range: (pixel / 127.5) - 1.0
    if (input_tensor->type == kTfLiteInt8) {
        int8_t *input_data = input_tensor->data.int8;
        for (int i = 0; i < INPUT_SIZE; i++) {
            // Step 1: MobileNetV2 normalization [0,255] -> [-1,1]
            float normalized = (float)rgb_image[i] / 127.5f - 1.0f;
            // Step 2: Quantize: q = (normalized / scale) + zero_point
            int32_t q = (int32_t)roundf(normalized / input_scale) + input_zero_point;
            // Clamp to int8 range
            if (q < -128) q = -128;
            if (q > 127) q = 127;
            input_data[i] = (int8_t)q;
        }
    } else if (input_tensor->type == kTfLiteUInt8) {
        uint8_t *input_data = input_tensor->data.uint8;
        for (int i = 0; i < INPUT_SIZE; i++) {
            // Step 1: MobileNetV2 normalization [0,255] -> [-1,1]
            float normalized = (float)rgb_image[i] / 127.5f - 1.0f;
            // Step 2: Quantize: q = (normalized / scale) + zero_point
            int32_t q = (int32_t)roundf(normalized / input_scale) + input_zero_point;
            if (q < 0) q = 0;
            if (q > 255) q = 255;
            input_data[i] = (uint8_t)q;
        }
    } else if (input_tensor->type == kTfLiteFloat32) {
        float *input_data = input_tensor->data.f;
        for (int i = 0; i < INPUT_SIZE; i++) {
            // MobileNetV2 normalization [0,255] -> [-1,1]
            input_data[i] = (float)rgb_image[i] / 127.5f - 1.0f;
        }
    } else {
        ESP_LOGE(TAG, "Unsupported input tensor type: %d", input_tensor->type);
        return ESP_ERR_NOT_SUPPORTED;
    }

    // Run inference
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke() failed");
        return ESP_FAIL;
    }

    int64_t end_time = esp_timer_get_time();
    result->inference_time_ms = (uint32_t)((end_time - start_time) / 1000);

    // Parse output
    int num_outputs = output_tensor->dims->data[output_tensor->dims->size - 1];
    ESP_LOGD(TAG, "Model has %d output(s)", num_outputs);

    // Get raw output value(s)
    float scores[2] = {0.0f, 0.0f};
    
    if (num_outputs == 1) {
        // Binary classifier with sigmoid output (single probability)
        // Output is P(velutina), so P(other) = 1 - P(velutina)
        float velutina_prob = 0.0f;
        
        if (output_tensor->type == kTfLiteInt8) {
            const int8_t *output_data = output_tensor->data.int8;
            velutina_prob = ((float)output_data[0] - output_zero_point) * output_scale;
        } else if (output_tensor->type == kTfLiteUInt8) {
            const uint8_t *output_data = output_tensor->data.uint8;
            velutina_prob = ((float)output_data[0] - output_zero_point) * output_scale;
        } else if (output_tensor->type == kTfLiteFloat32) {
            velutina_prob = output_tensor->data.f[0];
        }
        
        // Clamp to valid probability range
        if (velutina_prob < 0.0f) velutina_prob = 0.0f;
        if (velutina_prob > 1.0f) velutina_prob = 1.0f;
        
        scores[0] = 1.0f - velutina_prob;  // P(other)
        scores[1] = velutina_prob;          // P(velutina)
        
        ESP_LOGD(TAG, "Sigmoid output: velutina_prob=%.4f", velutina_prob);
        
    } else if (num_outputs >= 2) {
        // Softmax output with 2+ classes
        if (output_tensor->type == kTfLiteInt8) {
            const int8_t *output_data = output_tensor->data.int8;
            for (int i = 0; i < 2 && i < num_outputs; i++) {
                scores[i] = ((float)output_data[i] - output_zero_point) * output_scale;
            }
        } else if (output_tensor->type == kTfLiteUInt8) {
            const uint8_t *output_data = output_tensor->data.uint8;
            for (int i = 0; i < 2 && i < num_outputs; i++) {
                scores[i] = ((float)output_data[i] - output_zero_point) * output_scale;
            }
        } else if (output_tensor->type == kTfLiteFloat32) {
            const float *output_data = output_tensor->data.f;
            for (int i = 0; i < 2 && i < num_outputs; i++) {
                scores[i] = output_data[i];
            }
        }

        // Apply softmax if scores don't look like probabilities
        float sum = scores[0] + scores[1];
        if (sum < 0.9f || sum > 1.1f) {
            float max_score = (scores[0] > scores[1]) ? scores[0] : scores[1];
            float exp0 = expf(scores[0] - max_score);
            float exp1 = expf(scores[1] - max_score);
            float exp_sum = exp0 + exp1;
            scores[0] = exp0 / exp_sum;
            scores[1] = exp1 / exp_sum;
        }
    } else {
        ESP_LOGE(TAG, "Invalid number of outputs: %d", num_outputs);
        return ESP_FAIL;
    }

    // Store results
    result->class_scores[0] = scores[0];
    result->class_scores[1] = scores[1];

    // Determine class (threshold at 0.5)
    if (scores[1] > scores[0]) {
        result->class_id = HORNET_CLASS_VELUTINA;
        result->confidence = scores[1];
    } else {
        result->class_id = HORNET_CLASS_OTHER;
        result->confidence = scores[0];
    }

    ESP_LOGD(TAG, "Inference: class=%d (%s), confidence=%.2f%%, time=%lums",
             result->class_id, CLASS_NAMES[result->class_id],
             result->confidence * 100.0f, result->inference_time_ms);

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
    if (tensor_arena != nullptr) {
        free(tensor_arena);
        tensor_arena = nullptr;
    }
    
    interpreter = nullptr;
    input_tensor = nullptr;
    output_tensor = nullptr;
    model = nullptr;
    initialized = false;

    ESP_LOGI(TAG, "Inference engine deinitialized");
}

const char *inference_class_name(hornet_class_t class_id)
{
    if (class_id >= 0 && class_id <= 1) {
        return CLASS_NAMES[class_id];
    }
    return "unknown";
}

} // extern "C"
