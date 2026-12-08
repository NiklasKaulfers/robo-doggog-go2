#ifndef FOLLOW_BALLDETECTOR_H
#define FOLLOW_BALLDETECTOR_H

#include <vector>
#include "opencv2/core.hpp"

namespace robo::sdk::ml {

// a tennis ball in the camera frame
struct Ball {
    // center and radius in frame pixels
    cv::Point2f center;
    float radius = 0;
    // how round and full the blob is, 0..1
    float score = 0;

    cv::Rect2f box() const { return {center.x - radius, center.y - radius, 2 * radius, 2 * radius}; }
};

// Finds tennis balls in a camera frame by their color and shape: yellow-green blobs that
// are round and full. No model and no training, needs only OpenCV. Anything else that is
// the same yellow-green and round (a lime, a highlighter cap) is found as well, so the
// color range and shape limits at the top of BallDetector.cpp may need tuning for the
// lighting the robot is used in.
class BallDetector {

public:

    // balls in a BGR frame, the biggest (usually the nearest) first
    std::vector<Ball> detect(const cv::Mat& frame) const;
};
}

#endif //FOLLOW_BALLDETECTOR_H
