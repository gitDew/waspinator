#ifndef _yoloinference_hpp_
#define _yoloinference_hpp_

#include <string>
#include <vector>
#include <memory>
#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>
// [OPT-1] XNNPACK delegate for 2-4x faster inference on ARM
#include <tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h>
#include "structs.hpp"

class YoloInference
{
public:
    // [OPT-1][OPT-2] Constructor now accepts thread count for XNNPACK and TFLite multi-threading
    YoloInference(const std::string& modelPath);
    
    // [OPT-1] Destructor needed to clean up XNNPACK delegate
    ~YoloInference();
    
    /**
     * Run YOLO inference on a BGR image (accepts BGR directly)
     * Note: Input image MUST be 640x640 to match model input size
     */
    std::pair<std::vector<Detection>, Timings> run(const cv::Mat& bgr);
    
    int getInputWidth() const { return inputWidth_; }
    int getInputHeight() const { return inputHeight_; }

private:
    std::unique_ptr<tflite::FlatBufferModel> model_;
    std::unique_ptr<tflite::Interpreter> interpreter_;
    
    // [OPT-1] XNNPACK delegate pointer for cleanup
    TfLiteDelegate* xnnpackDelegate_;
    
    int inputIndex_;
    int inputWidth_;
    int inputHeight_;
    int inputChannels_;
    TfLiteType inputType_;
    const float CONF_THRES = 0.35f;
    const float IOU_THRES = 0.45f;

    // [OPT-9] Pre-allocated buffers to avoid per-frame allocations
    std::vector<Detection> allDets_;
    std::vector<Detection> finalDets_;
    std::vector<Detection> classDets_;

    std::vector<Detection> parseOutput(float* data, const std::vector<int>& dims,
                                        int imgW, int imgH);

};

#endif // _yoloinference_hpp_

