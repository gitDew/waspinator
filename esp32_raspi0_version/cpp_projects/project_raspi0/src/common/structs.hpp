#ifndef _structs_hpp_
#define _structs_hpp_

#include <opencv2/opencv.hpp>

// Detection structure
struct Detection {
    int classId;
    float confidence;
    float x1 = 0.0;
    float y1 = 0.0;
    float x2 = 0.0;
    float y2 = 0.0;
};

// Timing structure
struct Timings {
    double preprocessMs;
    double inferenceMs;
    double postprocessMs;
    double totalMs;
};

extern const std::vector<std::string> CLASS_NAMES;

#endif // _structs_hpp_
