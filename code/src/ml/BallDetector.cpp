#include "BallDetector.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include "opencv2/imgproc.hpp"
// contourArea, arcLength and minEnclosingCircle are in imgproc up to OpenCV 4 and in the
// new geometry module from OpenCV 5
#if __has_include(<opencv2/geometry.hpp>)
#include "opencv2/geometry.hpp"
#endif
#include "../logging/Logger.h"

namespace logging = robo::sdk::logging;

using namespace robo::sdk::ml;

// The felt of a tennis ball in OpenCV's HSV (hue 0..179). Measured on real photos: a new ball
// is optic yellow (hue about 30..40), an old or shaded one olive (up to about 55), a pale one
// has little saturation. Grass has the same hue, so a ball on a lawn can not be told by its
// color; the shape has to do it, and on a lawn it often can not
static constexpr int HUE_MIN = 26;
static constexpr int HUE_MAX = 62;
static constexpr int SATURATION_MIN = 60;
static constexpr int VALUE_MIN = 70;
// the frame is looked at this wide at most (the Go2's camera is 1280 wide, so it is used
// as it is): a ball 2.5 m away is only about 4 pixels in radius there, and shrinking the
// frame would lose it
static constexpr int MAX_WIDTH = 1280;
// The frame is looked at twice, as it is and at a quarter of the size. A seam, a logo or a
// reflection cuts a near ball into pieces at full size, a gap that is a few pixels in the
// small picture is bridged there. Small and far balls are only found at full size
static constexpr float COARSE_SCALE = 0.25f;
// blobs with a smaller radius (in the picture looked at) are noise. At full size with the Go2's
// camera this is a ball about 2.5 m away
static constexpr float MIN_RADIUS = 4;
// How round the blob's convex hull is: 1 for a circle. The hull and not the outline is judged, a
// logo or a shadowed side eats a notch into a ball but does not change its hull much
static constexpr float MIN_CIRCULARITY = 0.8f;
// share of the smallest enclosing circle the hull fills, 1 for a disc
static constexpr float MIN_FILL = 0.8f;
// share of the hull that is the color: a ball is mostly full, lace and spotty blobs are not
static constexpr float MIN_SOLIDITY = 0.6f;

// the trained model: a detection counts from this confidence, and of two boxes on the same
// ball (this much overlap) the less sure one goes
static constexpr float MODEL_SCORE = 0.35f;
static constexpr float MODEL_NMS = 0.45f;
// input sizes tried when loading, the first one that fits the model's output is used. 640
// is what YOLO is usually trained and exported at, and what is fast enough on the Jetson
static constexpr int MODEL_SIZES[] = {640, 960, 1280, 320, 416, 512, 768, 1024, 1536};
// the gray YOLO pads its pictures with
static constexpr int LETTERBOX_GRAY = 114;
// A model with 80 classes is the stock COCO one (4 + 80 attributes): its class 32 is "sports
// ball", which includes tennis balls, so a model that was not trained for balls works too,
// less well than one that was
static constexpr int COCO_ATTRIBUTES = 84;
static constexpr int COCO_SPORTS_BALL = 32;

int BallDetector::predictionCount(int inputSize) {
    const int s8 = inputSize / 8, s16 = inputSize / 16, s32 = inputSize / 32;
    return s8 * s8 + s16 * s16 + s32 * s32;
}

cv::Mat BallDetector::letterbox(const cv::Mat& frame, int size, Letterbox& info) {
    const float scale = std::min(static_cast<float>(size) / frame.cols, static_cast<float>(size) / frame.rows);
    const int width = std::max(1, static_cast<int>(std::lround(frame.cols * scale)));
    const int height = std::max(1, static_cast<int>(std::lround(frame.rows * scale)));
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(width, height), 0, 0, scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);

    const int padX = (size - width) / 2, padY = (size - height) / 2;
    cv::Mat canvas(size, size, CV_8UC3, cv::Scalar::all(LETTERBOX_GRAY));
    resized.copyTo(canvas(cv::Rect(padX, padY, width, height)));
    info.scale = scale;
    info.pad = cv::Point2f(static_cast<float>(padX), static_cast<float>(padY));
    info.size = size;
    return canvas;
}

std::vector<Ball> BallDetector::decode(const cv::Mat& output, const Letterbox& letterbox, float scoreThreshold, float nmsThreshold) {
    std::vector<Ball> balls;
    if (output.dims != 3 || output.size[0] != 1 || output.type() != CV_32F || letterbox.scale <= 0) return balls;

    // YOLOv8 and later give attributes x predictions (1 x 5 x 8400), older ones the
    // transposed; there are always far more predictions than attributes
    const int a = output.size[1], b = output.size[2];
    const bool attributesFirst = a < b;
    const int attributes = attributesFirst ? a : b;
    if (attributes < 5) return balls;
    const cv::Mat contiguous = output.isContinuous() ? output : output.clone();
    const cv::Mat flat(a, b, CV_32F, const_cast<float*>(contiguous.ptr<float>()));
    const cv::Mat rows = attributesFirst ? flat.t() : flat;

    // the score of the ball class: the first one in a ball model, "sports ball" in the COCO one
    const int scoreColumn = attributes == COCO_ATTRIBUTES ? 4 + COCO_SPORTS_BALL : 4;
    for (int i = 0; i < rows.rows; i++) {
        const float* row = rows.ptr<float>(i);
        const float score = row[scoreColumn];
        if (!(score >= scoreThreshold)) continue;

        Ball ball;
        ball.center = cv::Point2f((row[0] - letterbox.pad.x) / letterbox.scale, (row[1] - letterbox.pad.y) / letterbox.scale);
        ball.radius = (row[2] + row[3]) / 4 / letterbox.scale;
        ball.score = std::min(score, 1.0f);
        if (ball.radius >= 1) balls.push_back(ball);
    }

    // of boxes on the same ball the surest stays
    std::sort(balls.begin(), balls.end(), [](const Ball& x, const Ball& y) { return x.score > y.score; });
    std::vector<Ball> kept;
    for (const auto& ball : balls) {
        bool duplicate = false;
        for (const auto& other : kept) {
            const cv::Rect2f overlap = ball.box() & other.box();
            const float intersection = overlap.area();
            const float joined = ball.box().area() + other.box().area() - intersection;
            if (joined > 0 && intersection / joined > nmsThreshold) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) kept.push_back(ball);
    }
    std::sort(kept.begin(), kept.end(), [](const Ball& x, const Ball& y) { return x.radius > y.radius; });
    return kept;
}

bool BallDetector::loadModel(const std::string& resourceDir) {
    useColor();
    const auto path = std::filesystem::path(resourceDir) / MODEL_FILE;
    if (!std::filesystem::exists(path)) {
        logging::info("BallDetector", logging::text("no trained model (", path.string(), "), detecting balls by color"));
        return false;
    }

    std::string problem = "none of the input sizes fits its output";
    try {
        net = cv::dnn::readNetFromONNX(path.string());
        const cv::Mat blank(720, 1280, CV_8UC3, cv::Scalar::all(127));
        for (const int size : MODEL_SIZES) {
            try {
                Letterbox box;
                net.setInput(cv::dnn::blobFromImage(letterbox(blank, size, box), 1.0 / 255, cv::Size(size, size), cv::Scalar(), true, false));
                const cv::Mat output = net.forward();
                const int predictions = output.dims == 3 ? std::max(output.size[1], output.size[2]) : 0;
                if (predictions == predictionCount(size)) {
                    inputSize = size;
                    break;
                }
                problem = std::to_string(output.dims) + "-dimensional output" +
                          (output.dims == 3 ? " " + std::to_string(output.size[0]) + "x" + std::to_string(output.size[1]) + "x" + std::to_string(output.size[2]) : "") +
                          " for the input size " + std::to_string(size) + ", a YOLO detector gives 1 x 5 x " + std::to_string(predictionCount(size));
            } catch (const cv::Exception& e) {
                problem = e.what();
            }
        }
    } catch (const cv::Exception& e) {
        problem = e.what();
    }

    if (inputSize == 0) {
        net = cv::dnn::Net();
        logging::warn("BallDetector", logging::text(path.string(), " cannot be used on OpenCV ", CV_VERSION, " (", problem, "), detecting balls by color"));
        return false;
    }
    modelName = MODEL_FILE;
    logging::info("BallDetector", logging::text("detecting balls with the trained ", description()));
    return true;
}

void BallDetector::useColor() {
    net = cv::dnn::Net();
    inputSize = 0;
    modelName.clear();
    failureLogged = false;
}

std::string BallDetector::description() const {
    return usesModel() ? "model " + modelName + " (" + std::to_string(inputSize) + " px)" : "color";
}

std::vector<Ball> BallDetector::detect(const cv::Mat& frame) {
    return usesModel() ? detectByModel(frame) : detectByColor(frame);
}

std::vector<Ball> BallDetector::detectByModel(const cv::Mat& frame) {
    if (frame.empty() || frame.type() != CV_8UC3) return {};
    try {
        Letterbox box;
        net.setInput(cv::dnn::blobFromImage(letterbox(frame, inputSize, box), 1.0 / 255, cv::Size(inputSize, inputSize), cv::Scalar(), true, false));
        return decode(net.forward(), box, MODEL_SCORE, MODEL_NMS);
    } catch (const cv::Exception& e) {
        // no balls seen means the robot stands still, which is what should happen here
        if (!failureLogged) logging::error("BallDetector", logging::text("the ball model failed: ", e.what()));
        failureLogged = true;
        return {};
    }
}

// the round, tennis-ball colored blobs of the frame looked at this much smaller (1 = as it is)
static void findColoredBlobs(const cv::Mat& frame, float scale, float minRadius, std::vector<Ball>& balls) {
    cv::Mat small;
    if (scale < 1) cv::resize(frame, small, cv::Size(), scale, scale, cv::INTER_AREA);
    else small = frame;

    cv::Mat hsv, mask;
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(HUE_MIN, SATURATION_MIN, VALUE_MIN), cv::Scalar(HUE_MAX, 255, 255), mask);
    // the fuzz of the felt leaves gaps and a ragged edge: closing fills gaps up to 8 pixels,
    // opening removes specks
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        const double hullArea = cv::contourArea(hull);
        const double hullPerimeter = cv::arcLength(hull, true);
        if (hullArea <= 0 || hullPerimeter <= 0) continue;

        cv::Point2f center;
        float radius = 0;
        cv::minEnclosingCircle(hull, center, radius);
        if (radius < minRadius) continue;

        const float circularity = static_cast<float>(4 * CV_PI * hullArea / (hullPerimeter * hullPerimeter));
        const float fill = static_cast<float>(hullArea / (CV_PI * radius * radius));
        const float solidity = static_cast<float>(cv::contourArea(contour) / hullArea);
        if (circularity < MIN_CIRCULARITY || fill < MIN_FILL || solidity < MIN_SOLIDITY) continue;

        Ball ball;
        ball.center = center / scale;
        ball.radius = radius / scale;
        ball.score = std::min(1.0f, 0.5f * (circularity + fill));
        balls.push_back(ball);
    }
}

std::vector<Ball> BallDetector::detectByColor(const cv::Mat& frame) const {
    std::vector<Ball> found;
    if (frame.empty() || frame.type() != CV_8UC3) return found;

    // frames wider than the Go2's camera are first brought down to its size
    const float base = frame.cols > MAX_WIDTH ? static_cast<float>(MAX_WIDTH) / frame.cols : 1.0f;
    findColoredBlobs(frame, base, MIN_RADIUS * base, found);
    findColoredBlobs(frame, base * COARSE_SCALE, MIN_RADIUS, found);

    // a ball found at both sizes counts once, the surer one stays
    std::sort(found.begin(), found.end(), [](const Ball& a, const Ball& b) { return a.score > b.score; });
    std::vector<Ball> balls;
    for (const auto& ball : found) {
        bool twice = false;
        for (const auto& other : balls) {
            const float ratio = ball.radius / other.radius;
            if (cv::norm(ball.center - other.center) < 0.6f * std::max(ball.radius, other.radius) && ratio > 0.5f && ratio < 2.0f) {
                twice = true;
                break;
            }
        }
        if (!twice) balls.push_back(ball);
    }
    std::sort(balls.begin(), balls.end(), [](const Ball& a, const Ball& b) { return a.radius > b.radius; });
    return balls;
}
