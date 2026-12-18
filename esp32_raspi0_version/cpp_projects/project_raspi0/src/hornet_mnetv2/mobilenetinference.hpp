#ifndef _mobilenetinference_hpp_
#define _mobilenetinference_hpp_

#include <string>
#include <vector>
#include <memory>
#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>
#include "structs.hpp"

class MobileNetInference
{
public:
    MobileNetInference(const std::string& modelPath);
    
    /**
     * Run MobileNetV2 classification inference on an RGB image
     * Returns all class predictions with their confidences, sorted by confidence descending
     */
    std::pair<std::vector<Detection>, Timings> run(const cv::Mat& rgb);
    
    int getInputWidth() const { return inputWidth_; }
    int getInputHeight() const { return inputHeight_; }

private:
    std::unique_ptr<tflite::FlatBufferModel> model_;
    std::unique_ptr<tflite::Interpreter> interpreter_;
    int inputIndex_;
    int inputWidth_;
    int inputHeight_;
    int inputChannels_;
    TfLiteType inputType_;
    
    // Quantization parameters for int8 input
    float inputScale_;
    int32_t inputZeroPoint_;
    
    // Quantization parameters for int8 output
    float outputScale_;
    int32_t outputZeroPoint_;

    int8_t quantizeLutInt8_[256];
    uint8_t quantizeLutUint8_[256];
    
    //! Helper method to build input quantization lookup tables
    void _buildQuantizationLUTs();

    /**
     * Parse output tensor and return classification results
     */
    std::vector<Detection> parseOutput();

    /**
     * Apply softmax to convert logits to probabilities
     */
    std::vector<float> softmax(const std::vector<float>& logits);
};

#endif // _mobilenetinference_hpp_
