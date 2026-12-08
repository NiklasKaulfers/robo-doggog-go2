// Self-test of the face detector setup, needs only OpenCV and the models in ./res.
//
// "Face detection always fails" happens when the YuNet model in ./res can't run on the
// installed OpenCV: loading it works, the first detect() throws, and from then on every
// frame logs an error and finds nothing. This test runs the detector the way the app does
// (init, then looking at a frame) and checks that it works and logs no error. No face is
// needed: the failure is in running the network, not in what it sees. (YuNet doesn't find
// faces in drawn pictures, so a real photo is checked with `facecheck` instead.)
//
// Exit code 0 when all checks pass. Run from the code folder: ./res is needed.

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include "opencv2/core.hpp"
#include "../src/logging/Logger.h"
#include "../src/logging/LogStore.h"
#include "../src/ml/FaceRecognizer.h"

using namespace robo::sdk;
namespace fs = std::filesystem;

static int failures = 0;

static void check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok    " : "  FAIL  ") << what << std::endl;
    if (!condition) failures++;
}

int main() {
    if (!fs::is_directory("./res")) {
        std::cerr << "run from the code folder, ./res with the face models is needed" << std::endl;
        return 2;
    }

    const fs::path folder = fs::temp_directory_path() / ("facetest-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(folder);
    auto store = std::make_shared<logging::LogStore>((folder / "robo.db").string());
    logging::LoggerConfig cfg;
    cfg.consoleEcho = false;
    cfg.deviceId = "facetest";
    auto logger = std::make_shared<logging::Logger>(store, cfg);
    logging::setDefaultLogger(logger);

    std::cout << "1. the detector runs on the installed OpenCV (CV_VERSION " << CV_VERSION << ")" << std::endl;
    ml::FaceRecognizer faces;
    check(faces.init("./res"), "init() finds a YuNet model that runs");
    // a head region of a frame with nothing in it: no face, but the network has to run
    const cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(90, 120, 150));
    check(!faces.observe(frame, cv::Rect2f(200, 100, 160, 160)).found, "a blank head region has no face");
    check(faces.observeAll(frame).empty(), "a blank frame has no face");

    logging::clearDefaultLogger();
    logger->flush();
    std::string errors;
    for (const auto& record : store->fetchUnpushed(1000)) {
        if (record.level == logging::Level::Error) errors += "\n      [" + record.component + "] " + record.message;
    }
    check(errors.empty(), "nothing was logged as an error" + errors);

    logger.reset();
    std::error_code ignored;
    fs::remove_all(folder, ignored);

    if (failures) {
        std::cout << "\n" << failures << " check(s) FAILED" << std::endl;
        return 1;
    }
    std::cout << "\nall checks passed" << std::endl;
    return 0;
}
