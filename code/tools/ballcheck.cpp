// Checks the tennis ball detection on photos without the robot: runs the detector over
// them and, where a photo has labels, counts what it found, missed and got wrong, so
// "the detection is bad" becomes numbers that can be compared (color detection against a
// trained model, one model against the next). Needs only OpenCV, so it also runs on a laptop.
//
//   ballcheck <image-or-folder> [more ...] [--res DIR] [--out DIR] [--color] [--write-labels]
//
// --res DIR  folder with ball_detector.onnx, the trained model (default ./res). Without
//            one, or with --color, the balls are found by their color and shape
// --out DIR  write every photo with the detections and labels drawn in to DIR
// --write-labels  for photos without a .txt where balls were found, write one from the
//            detections, as a first draft to correct before training (--out shows them).
//            Never an empty one: a photo where nothing was found may well show a ball, and an
//            empty label would teach the model that it doesn't
//
// Labels are the ones used for training: next to photo.jpg a photo.txt with one line per
// ball, "0 x y width height" as fractions of the photo (the YOLO format). A photo.txt that
// is empty says there is no ball in the photo, which is what a lime or a yellow toy photo
// should get. A photo without a .txt is only shown, not counted.
//
// A detection is right when it is on a labelled ball (its center is inside the larger of
// the two circles). Exit code 0 (it is a report), 1 for wrong usage or no photos found.

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "../src/follow/BallPlanner.h"
#include "../src/ml/BallDetector.h"

using namespace robo::sdk;
namespace fs = std::filesystem;

static bool isHeic(const fs::path& path) {
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".heic" || ext == ".heif";
}

static bool isImage(const fs::path& path) {
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

struct Label {
    cv::Point2f center;
    float radius = 0;
};

static void writeLabels(const fs::path& file, const std::vector<ml::Ball>& balls, cv::Size size) {
    std::ofstream out(file);
    out << std::fixed << std::setprecision(6);
    for (const auto& ball : balls) {
        const cv::Rect2f box = ball.box() & cv::Rect2f(0, 0, static_cast<float>(size.width), static_cast<float>(size.height));
        if (box.area() <= 0) continue;
        out << "0 " << (box.x + box.width / 2) / size.width << " " << (box.y + box.height / 2) / size.height << " "
            << box.width / size.width << " " << box.height / size.height << "\n";
    }
}

// false if the photo has no label file; true with an empty list if the file is empty
static bool readLabels(const fs::path& file, cv::Size size, std::vector<Label>& labels) {
    std::ifstream in(file);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream parts(line);
        float cls, x, y, w, h;
        if (!(parts >> cls >> x >> y >> w >> h)) continue;
        labels.push_back({cv::Point2f(x * size.width, y * size.height), (w * size.width + h * size.height) / 4});
    }
    return true;
}

int main(int argc, char** argv) {
    std::string resourceDir = "./res", outDir;
    bool colorOnly = false, writeLabelFiles = false;
    int heicSkipped = 0;
    std::vector<fs::path> files;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--res" && i + 1 < argc) resourceDir = argv[++i];
        else if (arg == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (arg == "--color") colorOnly = true;
        else if (arg == "--write-labels") writeLabelFiles = true;
        else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "unknown argument " << arg << std::endl;
            return 1;
        } else if (fs::is_directory(arg)) {
            std::vector<fs::path> inFolder;
            for (const auto& entry : fs::directory_iterator(arg)) {
                if (entry.is_regular_file() && isImage(entry.path())) inFolder.push_back(entry.path());
                else if (entry.is_regular_file() && isHeic(entry.path())) heicSkipped++;
            }
            std::sort(inFolder.begin(), inFolder.end());
            files.insert(files.end(), inFolder.begin(), inFolder.end());
        } else if (fs::is_regular_file(arg) && isImage(arg)) {
            files.emplace_back(arg);
        } else if (fs::is_regular_file(arg) && isHeic(arg)) {
            std::cerr << arg << " is a HEIC photo, which this tool can't read: convert it with tools/ball-training/import_photos.sh" << std::endl;
            return 1;
        } else {
            std::cerr << arg << " is not a photo or a folder" << std::endl;
            return 1;
        }
    }
    if (heicSkipped > 0) {
        std::cerr << heicSkipped << " HEIC photo(s) skipped, this tool can't read them: convert them with tools/ball-training/import_photos.sh <folder>\n" << std::endl;
    }
    if (files.empty()) {
        std::cerr << "usage: ballcheck <image-or-folder> [more ...] [--res DIR] [--out DIR] [--color] [--write-labels]" << std::endl;
        return 1;
    }

    ml::BallDetector detector;
    if (!colorOnly) detector.loadModel(resourceDir);
    std::cout << "detecting with: " << detector.description() << "\n" << std::endl;
    if (!outDir.empty()) fs::create_directories(outDir);

    int photos = 0, labelled = 0, truePositives = 0, falsePositives = 0, misses = 0, labelsWritten = 0, nothingFound = 0;
    for (const auto& file : files) {
        // imread applies the EXIF orientation, so phone photos come out upright
        cv::Mat image = cv::imread(file.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cout << file.filename().string() << ": cannot be read" << std::endl;
            continue;
        }
        photos++;
        const auto balls = detector.detect(image);
        std::vector<Label> labels;
        const bool hasLabels = readLabels(fs::path(file).replace_extension(".txt"), image.size(), labels);

        // a first draft of the labels; this run still counts the photo as unlabelled
        if (writeLabelFiles && !hasLabels) {
            if (!balls.empty()) {
                writeLabels(fs::path(file).replace_extension(".txt"), balls, image.size());
                labelsWritten++;
            } else {
                nothingFound++;
            }
        }

        // each labelled ball is found by at most one detection
        std::vector<int> labelOf(balls.size(), -1);
        std::vector<bool> found(labels.size(), false);
        for (size_t l = 0; l < labels.size(); l++) {
            int best = -1;
            float bestDistance = 1e9f;
            for (size_t b = 0; b < balls.size(); b++) {
                if (labelOf[b] >= 0) continue;
                const float distance = static_cast<float>(cv::norm(balls[b].center - labels[l].center));
                if (distance <= std::max(balls[b].radius, labels[l].radius) && distance < bestDistance) {
                    best = static_cast<int>(b);
                    bestDistance = distance;
                }
            }
            if (best >= 0) {
                labelOf[best] = static_cast<int>(l);
                found[l] = true;
            }
        }

        std::cout << file.filename().string() << " (" << image.cols << "x" << image.rows << "): " << balls.size() << " ball(s)";
        if (hasLabels) std::cout << ", " << labels.size() << " labelled";
        std::cout << std::endl;
        for (size_t b = 0; b < balls.size(); b++) {
            std::cout << "      radius " << std::setw(4) << static_cast<int>(balls[b].radius) << " px at (" << static_cast<int>(balls[b].center.x) << ", "
                      << static_cast<int>(balls[b].center.y) << "), ~" << std::fixed << std::setprecision(2) << follow::BallPlanner::distanceOf(balls[b].radius, image.cols)
                      << " m if from the robot's camera, score " << balls[b].score;
            if (hasLabels) std::cout << (labelOf[b] >= 0 ? "  ok" : "  FALSE ALARM");
            std::cout << std::endl;
        }
        if (hasLabels) {
            labelled++;
            for (size_t l = 0; l < labels.size(); l++) {
                if (!found[l]) {
                    std::cout << "      MISSED a ball of radius " << static_cast<int>(labels[l].radius) << " px at (" << static_cast<int>(labels[l].center.x) << ", "
                              << static_cast<int>(labels[l].center.y) << ")" << std::endl;
                    misses++;
                }
            }
            for (size_t b = 0; b < balls.size(); b++) (labelOf[b] >= 0 ? truePositives : falsePositives)++;
        }

        if (!outDir.empty()) {
            cv::Mat annotated = image.clone();
            const int thickness = std::max(2, image.cols / 500);
            for (size_t l = 0; l < labels.size(); l++) {
                cv::circle(annotated, labels[l].center, std::max(1, static_cast<int>(labels[l].radius)) + thickness * 2,
                           found[l] ? cv::Scalar(255, 200, 0) : cv::Scalar(0, 165, 255), thickness);
            }
            for (size_t b = 0; b < balls.size(); b++) {
                const cv::Scalar color = !hasLabels || labelOf[b] >= 0 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
                cv::circle(annotated, balls[b].center, std::max(1, static_cast<int>(balls[b].radius)), color, thickness);
            }
            cv::imwrite((fs::path(outDir) / (file.stem().string() + ".png")).string(), annotated);
        }
    }

    std::cout << "\n" << photos << " photo(s), " << labelled << " with labels" << std::endl;
    if (writeLabelFiles) {
        std::cout << labelsWritten << " label file(s) written from what was detected: check them (--out draws them), correct or delete the wrong ones.\n"
                  << nothingFound << " photo(s) got none because nothing was found in them: label those yourself, or if they show no ball, make an empty .txt for them" << std::endl;
    }
    if (labelled == 0) {
        std::cout << "no labels (photo.txt next to photo.jpg), so nothing to count; detections drawn into --out only" << std::endl;
        return 0;
    }
    const int detections = truePositives + falsePositives, balls = truePositives + misses;
    std::cout << "found " << truePositives << " of " << balls << " labelled balls";
    if (balls > 0) std::cout << " (recall " << std::fixed << std::setprecision(0) << 100.0 * truePositives / balls << "%)";
    std::cout << ", " << falsePositives << " false alarm(s)";
    if (detections > 0) std::cout << " (precision " << std::fixed << std::setprecision(0) << 100.0 * truePositives / detections << "%)";
    std::cout << std::endl;
    return 0;
}
