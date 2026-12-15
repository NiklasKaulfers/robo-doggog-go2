#ifndef FOLLOW_BALLDETECTOR_H
#define FOLLOW_BALLDETECTOR_H

#include <string>
#include <vector>
#include "opencv2/core.hpp"
#include "opencv2/dnn.hpp"

namespace robo::sdk::ml {

// a tennis ball in the camera frame
struct Ball {
    // center and radius in frame pixels
    cv::Point2f center;
    float radius = 0;
    // how sure the detector is, 0..1 (the model's confidence, or how round and full the
    // colored blob is)
    float score = 0;

    cv::Rect2f box() const { return {center.x - radius, center.y - radius, 2 * radius, 2 * radius}; }
};

// Finds tennis balls in a camera frame. Two ways, the same result:
//  - a trained model, when res/ball_detector.onnx exists and runs (see loadModel and
//    docs/ball-model.md for which model it is and what a model has to be)
//  - otherwise their color and shape: yellow-green blobs that are round and full. No
//    training needed, but anything else of that yellow-green and round (a lime, a
//    highlighter cap) is a ball too, and the color range and shape limits at the top of
//    BallDetector.cpp may need tuning for the lighting the robot is used in.
class BallDetector {

public:

    static constexpr const char* MODEL_FILE = "ball_detector.onnx";

    // Uses the trained model in resourceDir/ball_detector.onnx from now on, if there is one
    // and it runs on the installed OpenCV (it is run once to see). Returns whether a model
    // is used; if not, the color detection is, and the reason is logged (a missing file is
    // only an info). The model has to be an Ultralytics YOLO detector exported to ONNX
    // (output 1 x (4 + classes) x N, or the transposed, without NMS inside): a one-class ball
    // model, or the stock 80-class COCO one, whose "sports ball" is used. Its input size (a
    // multiple of 32, e.g. 640) is found by trying
    bool loadModel(const std::string& resourceDir = "./res");
    // forgets the model, color detection again
    void useColor();
    bool usesModel() const { return inputSize > 0; }
    // what is detecting, for logs: "model ball_detector.onnx (640 px)" or "color"
    std::string description() const;

    // balls in a BGR frame, the biggest (usually the nearest) first
    std::vector<Ball> detect(const cv::Mat& frame);
    // the same by color and shape alone, whatever is loaded
    std::vector<Ball> detectByColor(const cv::Mat& frame) const;

    // --- parts of the model path, public so they can be tested without a model ---

    // how a frame was fitted into the model's square input: scaled to fit, centered, gray
    // borders (how YOLO is trained, a stretched picture would give round balls an oval)
    struct Letterbox {
        float scale = 1;
        cv::Point2f pad;
        int size = 0;
    };
    static cv::Mat letterbox(const cv::Mat& frame, int size, Letterbox& info);
    // the balls in a model output (1 x attributes x N or 1 x N x attributes, the attributes
    // being center x, y, width, height and the scores of the classes, the ball class's counts, in the model's input pixels), in
    // frame pixels with overlapping ones merged. Empty if the output has another shape
    static std::vector<Ball> decode(const cv::Mat& output, const Letterbox& letterbox, float scoreThreshold, float nmsThreshold);
    // predictions of a YOLO model (three scales, strides 8, 16 and 32) for a square input
    static int predictionCount(int inputSize);

private:

    cv::dnn::Net net;
    // the model's input size, 0 without a model
    int inputSize = 0;
    std::string modelName;
    // a model that fails while running is logged once, not every frame
    bool failureLogged = false;

    std::vector<Ball> detectByModel(const cv::Mat& frame);
};
}

#endif //FOLLOW_BALLDETECTOR_H
