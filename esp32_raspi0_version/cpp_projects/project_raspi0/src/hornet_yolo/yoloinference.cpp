#include <iostream>
#include <cstring>
#include "yoloinference.hpp"
#include "helperfuncs.hpp"

YoloInference::YoloInference(const std::string& modelPath)
    : xnnpackDelegate_(nullptr)
{
    static const int numThreads = 4;

    // Load the TFLite model
    model_ = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model_) {
        throw std::runtime_error("Failed to load model from: " + modelPath);
    }

    // Build the interpreter
    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder(*model_, resolver);
    
    builder.SetNumThreads(numThreads);
    builder(&interpreter_);

    if (!interpreter_) {
        throw std::runtime_error("Failed to create interpreter");
    }

    interpreter_->SetNumThreads(numThreads);

    TfLiteXNNPackDelegateOptions xnnpack_options = TfLiteXNNPackDelegateOptionsDefault();
    xnnpack_options.num_threads = numThreads;
    xnnpackDelegate_ = TfLiteXNNPackDelegateCreate(&xnnpack_options);
    
    if (xnnpackDelegate_ != nullptr) {
        if (interpreter_->ModifyGraphWithDelegate(xnnpackDelegate_) != kTfLiteOk) {
            std::cerr << "Warning: Failed to apply XNNPACK delegate, falling back to default" << std::endl;
            TfLiteXNNPackDelegateDelete(xnnpackDelegate_);
            xnnpackDelegate_ = nullptr;
        } else {
            std::cout << "XNNPACK delegate enabled with " << numThreads << " threads" << std::endl;
        }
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

    allDets_.reserve(100);
    finalDets_.reserve(50);
    classDets_.reserve(50);

    std::cout << "Model loaded: " << modelPath << std::endl;
    std::cout << "Input size: " << inputWidth_ << "x" << inputHeight_
              << "x" << inputChannels_ << std::endl;
    std::cout << "Input type: " << (inputType_ == kTfLiteFloat32 ? "float32" : "uint8") << std::endl;
}

YoloInference::~YoloInference()
{
    if (xnnpackDelegate_ != nullptr) {
        TfLiteXNNPackDelegateDelete(xnnpackDelegate_);
        xnnpackDelegate_ = nullptr;
    }
}

std::pair<std::vector<Detection>, Timings> YoloInference::run(const cv::Mat& bgr)
{
    auto tStart = std::chrono::high_resolution_clock::now();

    // Validate input size matches model requirements
    if (bgr.cols != inputWidth_ || bgr.rows != inputHeight_) {
        throw std::runtime_error("Input image must be " + std::to_string(inputWidth_) + "x" + 
                                 std::to_string(inputHeight_) + ", got " + 
                                 std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows));
    }

    // Preprocessing
    auto t0 = std::chrono::high_resolution_clock::now();

    // Prepare input tensor
    if (inputType_ == kTfLiteFloat32)
    {
        // [OPT-4] Create cv::Mat directly on TFLite buffer to eliminate intermediate copy
        float* inputData = interpreter_->typed_input_tensor<float>(0);
        cv::Mat floatImg(inputHeight_, inputWidth_, CV_32FC3, inputData);
        
        // Convert BGR to RGB and normalize in one step, writing directly to tensor
        cv::Mat rgbImg;
        cv::cvtColor(bgr, rgbImg, cv::COLOR_BGR2RGB);
        rgbImg.convertTo(floatImg, CV_32FC3, 1.0 / 255.0);
        // No memcpy needed - data is already in the tensor buffer
    }
    else
    {
        // [OPT-3] uint8 path for quantized models (2-3x faster inference)
        uint8_t* inputData = interpreter_->typed_input_tensor<uint8_t>(0);
        
        // Convert BGR to RGB and copy to tensor
        cv::Mat rgbImg;
        cv::cvtColor(bgr, rgbImg, cv::COLOR_BGR2RGB);
        std::memcpy(inputData, rgbImg.data, inputWidth_ * inputHeight_ * inputChannels_);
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

    // Get output tensor
    int outputIndex = interpreter_->outputs()[0];
    TfLiteTensor* outputTensor = interpreter_->tensor(outputIndex);
    float* outputData = interpreter_->typed_output_tensor<float>(0);

    // Get output dimensions
    int numDims = outputTensor->dims->size;
    std::vector<int> dims;
    for (int i = 0; i < numDims; i++) {
        dims.push_back(outputTensor->dims->data[i]);
    }

#ifdef DEBUG
        std::cout << "[DEBUG] Output shape: ";
        for (int d : dims) std::cout << d << " ";
        std::cout << std::endl;
#endif // DEBUG

    // Parse output based on format
    std::vector<Detection> dets = parseOutput(outputData, dims, inputWidth_, inputHeight_);

    t1 = std::chrono::high_resolution_clock::now();
    double tPost = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto tEnd = std::chrono::high_resolution_clock::now();
    double tTotal = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

    Timings timings{tPre, tInf, tPost, tTotal};
    return {dets, timings};
}

/**
     * Parse YOLO output tensor based on format detection
     * [OPT-9] Uses pre-allocated buffers to reduce allocations
     * Note: Input is expected to be 640x640, matching model size (no letterbox needed)
     */
std::vector<Detection> YoloInference::parseOutput(float* data, const std::vector<int>& dims,
                                                   int imgW, int imgH) {
    int nc = CLASS_NAMES.size();
    
    // [OPT-9] Clear and reuse pre-allocated buffer instead of creating new vector
    allDets_.clear();

    // Determine output format and shape
    int numDetections, numFeatures;
    bool needTranspose = false;

    if (dims.size() == 3) {
        // Shape: (1, X, Y)
        int d1 = dims[1];
        int d2 = dims[2];

        if (d1 == 4 + nc || d1 == 5 + nc) {
            // Shape: (1, features, detections) -> needs transpose
            numFeatures = d1;
            numDetections = d2;
            needTranspose = true;
        } else {
            // Shape: (1, detections, features)
            numDetections = d1;
            numFeatures = d2;
        }
    } else if (dims.size() == 2) {
        numDetections = dims[0];
        numFeatures = dims[1];
    } else {
        std::cerr << "Unexpected output dimensions" << std::endl;
        return {};
    }

#ifdef DEBUG
        std::cout << "[DEBUG] numDetections=" << numDetections
                  << ", numFeatures=" << numFeatures
                  << ", needTranspose=" << needTranspose << std::endl;
#endif // DEBUG

    // Detect output format
    bool isPostNms = (numFeatures == 6);

    if (isPostNms) {
        // YOLO26 End-to-End format: [x1, y1, x2, y2, confidence, class_id]
#ifdef DEBUG
            std::cout << "[DEBUG] Detected YOLO26 END-TO-END format" << std::endl;
#endif // DEBUG

        for (int i = 0; i < numDetections; i++) {
            int idx = needTranspose ? i : i * numFeatures;

            float x1 = needTranspose ? data[0 * numDetections + i] : data[idx + 0];
            float y1 = needTranspose ? data[1 * numDetections + i] : data[idx + 1];
            float x2 = needTranspose ? data[2 * numDetections + i] : data[idx + 2];
            float y2 = needTranspose ? data[3 * numDetections + i] : data[idx + 3];
            float conf = needTranspose ? data[4 * numDetections + i] : data[idx + 4];
            int clsId = static_cast<int>(needTranspose ? data[5 * numDetections + i] : data[idx + 5]);

            // Check if normalized coordinates
            if (x2 <= 1.5f) {
                x1 *= inputWidth_;
                x2 *= inputWidth_;
                y1 *= inputHeight_;
                y2 *= inputHeight_;
            }

            if (conf >= CONF_THRES) {
                Detection det;
                det.classId = clsId;
                det.confidence = conf;
                det.x1 = x1;
                det.y1 = y1;
                det.x2 = x2;
                det.y2 = y2;

                clampBboxToImage(det.x1, det.y1, det.x2, det.y2, imgW, imgH);
                allDets_.push_back(det);
            }
        }
    } else {
        // Raw YOLO format
        bool hasObjness = (numFeatures == 5 + nc);

#ifdef DEBUG
            std::cout << "[DEBUG] Raw YOLO format, hasObjness=" << hasObjness << std::endl;
#endif // DEBUG

        for (int i = 0; i < numDetections; i++) {
            float cx, cy, bw, bh;
            std::vector<float> clsScores(nc);
            float objConf = 1.0f;

            if (needTranspose) {
                cx = data[0 * numDetections + i];
                cy = data[1 * numDetections + i];
                bw = data[2 * numDetections + i];
                bh = data[3 * numDetections + i];

                if (hasObjness) {
                    objConf = data[4 * numDetections + i];
                    for (int c = 0; c < nc; c++) {
                        clsScores[c] = data[(5 + c) * numDetections + i];
                    }
                } else {
                    for (int c = 0; c < nc; c++) {
                        clsScores[c] = data[(4 + c) * numDetections + i];
                    }
                }
            } else {
                int idx = i * numFeatures;
                cx = data[idx + 0];
                cy = data[idx + 1];
                bw = data[idx + 2];
                bh = data[idx + 3];

                if (hasObjness) {
                    objConf = data[idx + 4];
                    for (int c = 0; c < nc; c++) {
                        clsScores[c] = data[idx + 5 + c];
                    }
                } else {
                    for (int c = 0; c < nc; c++) {
                        clsScores[c] = data[idx + 4 + c];
                    }
                }
            }

            // Check if coordinates are normalized
            if (cx <= 1.5f && cy <= 1.5f) {
                cx *= inputWidth_;
                cy *= inputHeight_;
                bw *= inputWidth_;
                bh *= inputHeight_;
            }

            // Apply sigmoid if needed (raw logits)
            float minScore = *std::min_element(clsScores.begin(), clsScores.end());
            if (minScore < 0.3f) {
                if (hasObjness) objConf = sigmoid(objConf);
                for (float& s : clsScores) s = sigmoid(s);
            }

            // Find best class
            int bestCls = 0;
            float bestScore = clsScores[0];
            for (int c = 1; c < nc; c++) {
                if (clsScores[c] > bestScore) {
                    bestScore = clsScores[c];
                    bestCls = c;
                }
            }

            float conf = objConf * bestScore;

            if (conf >= CONF_THRES) {
                Detection det;
                det.classId = bestCls;
                det.confidence = conf;
                det.x1 = cx - bw / 2;
                det.y1 = cy - bh / 2;
                det.x2 = cx + bw / 2;
                det.y2 = cy + bh / 2;

                clampBboxToImage(det.x1, det.y1, det.x2, det.y2, imgW, imgH);
                allDets_.push_back(det);
            }
        }
    }

    // [OPT-9] Apply NMS per class using pre-allocated buffers
    finalDets_.clear();
    for (int c = 0; c < nc; c++) {
        // [OPT-9] Reuse pre-allocated class detection buffer
        classDets_.clear();
        for (const auto& det : allDets_) {
            if (det.classId == c) {
                classDets_.push_back(det);
            }
        }

        if (classDets_.empty()) continue;

        auto keepIndices = nmsXyxy(classDets_, IOU_THRES);
        for (int idx : keepIndices) {
            finalDets_.push_back(classDets_[idx]);
        }
    }

    // Sort by confidence
    std::sort(finalDets_.begin(), finalDets_.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });

    return finalDets_;
}
