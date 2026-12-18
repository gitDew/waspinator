#include <numeric>
#include "helperfuncs.hpp"


/**
 * Calculate IoU (Intersection over Union) for two bounding boxes in xyxy format
 */
float iouXyxy(const Detection& a, const Detection& b)
{
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);

    float iw = std::max(0.0f, x2 - x1);
    float ih = std::max(0.0f, y2 - y1);
    float inter = iw * ih;

    float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);

    return inter / (areaA + areaB - inter + 1e-9f);
}

std::vector<int> nmsXyxy(const std::vector<Detection>& boxes, float iouThres)
{
    const size_t n = boxes.size();
    if (n == 0) return {};
    
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    // Sort by confidence (descending)
    std::sort(indices.begin(), indices.end(), [&boxes](int i, int j) {
        return boxes[i].confidence > boxes[j].confidence;
    });

    std::vector<int> keep;
    keep.reserve(n);
    std::vector<bool> suppressed(n, false);

    for (size_t i = 0; i < n; ++i)
    {
        int idx = indices[i];
        if (suppressed[idx]) continue;

        keep.push_back(idx);

        for (size_t j = i + 1; j < n; j++) {
            int other = indices[j];
            if (!suppressed[other] && iouXyxy(boxes[idx], boxes[other]) >= iouThres) {
                suppressed[other] = true;
            }
        }
    }

    return keep;
}

void clampBboxToImage(float& x1, float& y1, float& x2, float& y2, int imgW, int imgH)
{
    x1 = std::clamp(x1, 0.0f, static_cast<float>(imgW - 1));
    y1 = std::clamp(y1, 0.0f, static_cast<float>(imgH - 1));
    x2 = std::clamp(x2, 0.0f, static_cast<float>(imgW - 1));
    y2 = std::clamp(y2, 0.0f, static_cast<float>(imgH - 1));
}
