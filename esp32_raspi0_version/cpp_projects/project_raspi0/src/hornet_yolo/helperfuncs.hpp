#ifndef _helperfuncs_hpp_
#define _helperfuncs_hpp_

#include "structs.hpp"

#define sigmoid( X ) ( 1.0f / (1.0f + std::exp( -( X ) ) ) )

float iouXyxy(const Detection& a, const Detection& b);

// [OPT-7] Optimized NMS with reduced complexity
std::vector<int> nmsXyxy(const std::vector<Detection>& boxes, float iouThres);

// Clamp bounding box coordinates to image boundaries
void clampBboxToImage(float& x1, float& y1, float& x2, float& y2, int imgW, int imgH);

#endif // _helperfuncs_hpp_
