#include <cmath>
#include <algorithm>
#include "mobilenetinference.hpp"

MobileNetInference::MobileNetInference(const std::string& modelPath) {
    // Load the TFLite model
    model_ = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model_) {
        throw std::runtime_error("Failed to load model from: " + modelPath);
    }

    // Build the interpreter
    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder(*model_, resolver);
    builder(&interpreter_);

    if (!interpreter_) {
        throw std::runtime_error("Failed to create interpreter");
    }

    // Allocate tensors
    if (interpreter_->AllocateTensors() != kTfLiteOk) {
        throw std::runtime_error("Failed to allocate tensors");
    }

    // Get input tensor details
    inputIndex_ = interpreter_->inputs()[0];
    TfLiteTensor* inputTensor = interpreter_->tensor(inputIndex_);

    inputHeight_ = inputTensor->dims->data[1];
    inputWidth_ = inputTensor->dims->data[2];
    inputChannels_ = inputTensor->dims->data[3];
    inputType_ = inputTensor->type;

    // Get quantization parameters for input (for int8 models)
    if (inputType_ == kTfLiteInt8 || inputType_ == kTfLiteUInt8) {
        inputScale_ = inputTensor->params.scale;
        inputZeroPoint_ = inputTensor->params.zero_point;
    } else {
        inputScale_ = 1.0f;
        inputZeroPoint_ = 0;
    }

    // Get output quantization parameters
    int outputIndex = interpreter_->outputs()[0];
    TfLiteTensor* outputTensor = interpreter_->tensor(outputIndex);
    if (outputTensor->type == kTfLiteInt8 || outputTensor->type == kTfLiteUInt8) {
        outputScale_ = outputTensor->params.scale;
        outputZeroPoint_ = outputTensor->params.zero_point;
    } else {
        outputScale_ = 1.0f;
        outputZeroPoint_ = 0;
    }

    std::cout << "Model loaded: " << modelPath << std::endl;
    std::cout << "Input size: " << inputWidth_ << "x" << inputHeight_
              << "x" << inputChannels_ << std::endl;
    
    std::string typeStr;
    switch (inputType_) {
        case kTfLiteFloat32: typeStr = "float32"; break;
        case kTfLiteInt8:    typeStr = "int8"; break;
        case kTfLiteUInt8:   typeStr = "uint8"; break;
        default:             typeStr = "unknown"; break;
    }
    std::cout << "Input type: " << typeStr << std::endl;
    
    if (inputType_ == kTfLiteInt8 || inputType_ == kTfLiteUInt8) {
        std::cout << "Input quantization - scale: " << inputScale_ 
                  << ", zero_point: " << inputZeroPoint_ << std::endl;
        std::cout << "Output quantization - scale: " << outputScale_ 
                  << ", zero_point: " << outputZeroPoint_ << std::endl;
    }

    _buildQuantizationLUTs();
}

void MobileNetInference::_buildQuantizationLUTs()
{
    for (int p = 0; p < 256; p++)
    {
        // MobileNetV2 normalization: [0,255] -> [-1,1] (pixel / 127.5 - 1.0)
        float normalized = static_cast<float>(p) / 127.5f - 1.0f;
        
        // Int8 quantization: q = (r / scale) + zero_point, clamped to [-128, 127]
        int32_t quantizedInt8 = static_cast<int32_t>(std::round(normalized / inputScale_)) + inputZeroPoint_;
        quantizedInt8 = std::max(-128, std::min(127, quantizedInt8));
        quantizeLutInt8_[p] = static_cast<int8_t>(quantizedInt8);
        
        // UInt8 quantization: q = (r / scale) + zero_point, clamped to [0, 255]
        int32_t quantizedUint8 = static_cast<int32_t>(std::round(normalized / inputScale_)) + inputZeroPoint_;
        quantizedUint8 = std::max(0, std::min(255, quantizedUint8));
        quantizeLutUint8_[p] = static_cast<uint8_t>(quantizedUint8);
    }
}

std::pair<std::vector<Detection>, Timings> MobileNetInference::run(const cv::Mat& rgb)
{
    auto tStart = std::chrono::high_resolution_clock::now();

    // Preprocessing
    auto t0 = std::chrono::high_resolution_clock::now();

    // Resize image to model input size (MobileNet typically uses direct resize, not letterbox)
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(inputWidth_, inputHeight_));

    // Prepare input tensor based on input type
    if (inputType_ == kTfLiteFloat32) {
        float* inputData = interpreter_->typed_input_tensor<float>(0);
        cv::Mat floatImg;
        // MobileNetV2 typically uses [-1, 1] normalization
        resized.convertTo(floatImg, CV_32FC3, 1.0 / 127.5, -1.0);
        std::memcpy(inputData, floatImg.data, inputWidth_ * inputHeight_ * inputChannels_ * sizeof(float));
    } else if (inputType_ == kTfLiteInt8)
    {
        int8_t* inputData = interpreter_->typed_input_tensor<int8_t>(0);
        for (int i = 0; i < inputHeight_ * inputWidth_ * inputChannels_; i++)
        {
            inputData[i] = quantizeLutInt8_[resized.data[i]];
        }
    }
    else if (inputType_ == kTfLiteUInt8)
    {
        // Use pre-computed lookup table instead of per-pixel floating-point operations
        uint8_t* inputData = interpreter_->typed_input_tensor<uint8_t>(0);
        for (int i = 0; i < inputHeight_ * inputWidth_ * inputChannels_; i++)
        {
            inputData[i] = quantizeLutUint8_[resized.data[i]];
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double tPre = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Inference
    t0 = std::chrono::high_resolution_clock::now();
    if (interpreter_->Invoke() != kTfLiteOk) {
        throw std::runtime_error("Failed to invoke interpreter");
    }
    t1 = std::chrono::high_resolution_clock::now();
    double tInf = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Postprocessing
    t0 = std::chrono::high_resolution_clock::now();
    
    std::vector<Detection> results = parseOutput();

    assert( 2 == results.size() );
    assert( results[0].confidence >= results[1].confidence );

    t1 = std::chrono::high_resolution_clock::now();
    double tPost = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto tEnd = std::chrono::high_resolution_clock::now();
    double tTotal = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

    Timings timings{tPre, tInf, tPost, tTotal};
    return {results, timings};
}

std::vector<Detection> MobileNetInference::parseOutput()
{
    int outputIndex = interpreter_->outputs()[0];
    TfLiteTensor* outputTensor = interpreter_->tensor(outputIndex);
    
    // Get number of output values from tensor
    int numOutputs = outputTensor->dims->data[outputTensor->dims->size - 1];

    // Extract output value(s) based on output type
    std::vector<float> outputValues(numOutputs);
    
    if (outputTensor->type == kTfLiteFloat32) {
        float* outputData = interpreter_->typed_output_tensor<float>(0);
        for (int i = 0; i < numOutputs; i++) {
            outputValues[i] = outputData[i];
        }
    } else if (outputTensor->type == kTfLiteInt8) {
        int8_t* outputData = interpreter_->typed_output_tensor<int8_t>(0);
        // Dequantize: r = (q - zero_point) * scale
        for (int i = 0; i < numOutputs; i++) {
            outputValues[i] = (static_cast<float>(outputData[i]) - outputZeroPoint_) * outputScale_;
        }
    } else if (outputTensor->type == kTfLiteUInt8) {
        uint8_t* outputData = interpreter_->typed_output_tensor<uint8_t>(0);
        // Dequantize: r = (q - zero_point) * scale
        for (int i = 0; i < numOutputs; i++) {
            outputValues[i] = (static_cast<float>(outputData[i]) - outputZeroPoint_) * outputScale_;
        }
    }

    // Handle binary classification with single sigmoid output
    // Model outputs: 1.0 = velutina, 0.0 = other
    // CLASS_NAMES = {"vespa_velutina", "other"} where index 0 = velutina, index 1 = other
    std::vector<float> probs(2);
    if (numOutputs == 1) {
        // Single sigmoid output: value is P(velutina)
        float velutinaProb = outputValues[0];
        probs[0] = velutinaProb;        // P(vespa_velutina)
        probs[1] = 1.0f - velutinaProb; // P(other)

    } else {
        // Multi-class output: apply softmax
        probs = softmax(outputValues);
    }

    // Create Detection results for both classes
    std::vector<Detection> results;
    results.reserve(2);
    
    for (int i = 0; i < 2; i++) {
        Detection cls;
        cls.classId = i;
        cls.confidence = probs[i];
        results.push_back(cls);
    }

    // Sort by confidence descending
    std::sort(results.begin(), results.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });

    return results;
}

std::vector<float> MobileNetInference::softmax(const std::vector<float>& logits)
{
    std::vector<float> result(logits.size());
    
    // Find max for numerical stability
    float maxVal = *std::max_element(logits.begin(), logits.end());
    
    // Compute exp and sum
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); i++) {
        result[i] = std::exp(logits[i] - maxVal);
        sum += result[i];
    }
    
    // Normalize
    for (size_t i = 0; i < result.size(); i++) {
        result[i] /= sum;
    }
    
    return result;
}
