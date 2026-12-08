#include "BallDetector.h"

#include <algorithm>
#include <cmath>
#include "opencv2/imgproc.hpp"
// contourArea, arcLength and minEnclosingCircle are in imgproc up to OpenCV 4 and in the
// new geometry module from OpenCV 5
#if __has_include(<opencv2/geometry.hpp>)
#include "opencv2/geometry.hpp"
#endif

using namespace robo::sdk::ml;

// The felt of a tennis ball in OpenCV's HSV (hue 0..179): optic yellow is around 30..40,
// indoor light makes it more yellow, shade more green. Saturation and value keep out
// white walls and dark corners
static constexpr int HUE_MIN = 24;
static constexpr int HUE_MAX = 50;
static constexpr int SATURATION_MIN = 80;
static constexpr int VALUE_MIN = 70;
// the frame is looked at this wide at most (the Go2's camera is 1280 wide, so it is used
// as it is): a ball 2.5 m away is only about 4 pixels in radius there, and shrinking the
// frame would lose it
static constexpr int MAX_WIDTH = 1280;
// blobs with a smaller radius (in the frame as given) are noise or too far away to chase.
// With the Go2's camera this is a ball about 2.5 m away
static constexpr float MIN_RADIUS = 4;
// a circle has 1, the seam and the blur of a ball in motion take a bit off
static constexpr float MIN_CIRCULARITY = 0.7f;
// share of the smallest enclosing circle the blob fills, 1 for a disc
static constexpr float MIN_FILL = 0.7f;

std::vector<Ball> BallDetector::detect(const cv::Mat& frame) const {
    std::vector<Ball> balls;
    if (frame.empty() || frame.type() != CV_8UC3) return balls;

    const float scale = frame.cols > MAX_WIDTH ? static_cast<float>(MAX_WIDTH) / frame.cols : 1.0f;
    cv::Mat small;
    if (scale < 1) cv::resize(frame, small, cv::Size(), scale, scale, cv::INTER_AREA);
    else small = frame;

    cv::Mat hsv, mask;
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(HUE_MIN, SATURATION_MIN, VALUE_MIN), cv::Scalar(HUE_MAX, 255, 255), mask);
    // the seam, highlights and the fuzz of the felt leave gaps and a ragged edge that would
    // cut a near ball into pieces that are not round: closing fills gaps up to 8 pixels,
    // opening removes specks
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        const double perimeter = cv::arcLength(contour, true);
        if (area <= 0 || perimeter <= 0) continue;

        cv::Point2f center;
        float radius = 0;
        cv::minEnclosingCircle(contour, center, radius);
        if (radius / scale < MIN_RADIUS) continue;

        const float circularity = static_cast<float>(4 * CV_PI * area / (perimeter * perimeter));
        const float fill = static_cast<float>(area / (CV_PI * radius * radius));
        if (circularity < MIN_CIRCULARITY || fill < MIN_FILL) continue;

        Ball ball;
        ball.center = center / scale;
        ball.radius = radius / scale;
        ball.score = std::min(1.0f, 0.5f * (circularity + fill));
        balls.push_back(ball);
    }
    std::sort(balls.begin(), balls.end(), [](const Ball& a, const Ball& b) { return a.radius > b.radius; });
    return balls;
}
