#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <memory>
#include <thread>

#include "core/Control.h"
#include "logging/Logger.h"
#include "tricks/TurnToPerson.h"
#include "tricks/SitStandApproach.h"
#include "tricks/FollowPerson.h"

using namespace robo::sdk;
using namespace robo::sdk::core;
namespace logging = robo::sdk::logging;

// the log store keeps at most this much by default (MB), see --log-max-mb
static constexpr long DEFAULT_LOG_MAX_MB = 256;

static void usage(const char* program) {
    std::cout << "usage: " << program << " [photos-folder] [--target DIR] [--debug DIR] [--balls] [--record DIR] [--no-target] [--log-db FILE] [--log-max-mb N]\n"
              << "\n"
              << "  photos-folder, --target DIR  photos (jpg/png) of the person to follow. Only the\n"
              << "                               person whose face matches them is followed. Defaults\n"
              << "                               to ./res/target when that folder has photos. Without\n"
              << "                               any photos the robot follows tennis balls instead\n"
              << "  --debug DIR                  write an annotated camera frame per second to DIR\n"
              << "                               (tracks, faces, clothing regions, similarities, or\n"
              << "                               the ball and its distance)\n"
              << "  --balls                      follow tennis balls even if there are photos\n"
              << "  --record DIR                 save the camera's pictures, as they are, to DIR once a\n"
              << "                               second (at most 1000 per run), to check the ball\n"
              << "                               detection on. They may show people\n"
              << "  --no-target                  ignore ./res/target and follow the first person seen,\n"
              << "                               learning their face and clothes from the camera\n"
              << "  --log-db FILE                where the log is saved until it is uploaded\n"
              << "                               (default logs/robo.db). The dog's id in it is\n"
              << "                               ROBO_DEVICE_ID, or the hostname if that is unset\n"
              << "  --log-max-mb N               the log file is kept below about N MB, uploaded\n"
              << "                               records are deleted first (default " << DEFAULT_LOG_MAX_MB << ")\n"
              << std::endl;
}

// whether the folder holds a photo; without one there is nobody to look for by face
static bool hasPhotos(const std::string& folder) {
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") return true;
    }
    return false;
}

// the log is saved on every way out of main: declared before the robot objects, it is
// destroyed after them, so what they log while shutting down is saved too
struct LogSession {
    std::shared_ptr<logging::Logger> logger;
    ~LogSession() {
        logging::clearDefaultLogger();
        // the destructor saves what is still queued
        logger.reset();
    }
};

int main(int argc, char** argv)
{
    std::string targetImages;
    std::string debugDir;
    std::string recordDir;
    std::string logDb = "logs/robo.db";
    long logMaxMb = DEFAULT_LOG_MAX_MB;
    bool noTarget = false;
    bool balls = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        } else if (arg == "--target" && i + 1 < argc) {
            targetImages = argv[++i];
        } else if (arg == "--debug" && i + 1 < argc) {
            debugDir = argv[++i];
        } else if (arg == "--record" && i + 1 < argc) {
            recordDir = argv[++i];
        } else if (arg == "--log-db" && i + 1 < argc) {
            logDb = argv[++i];
        } else if (arg == "--log-max-mb" && i + 1 < argc) {
            char* end = nullptr;
            logMaxMb = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || logMaxMb <= 0) {
                std::cerr << "--log-max-mb needs a positive number of MB" << std::endl;
                return 1;
            }
        } else if (arg == "--no-target") {
            noTarget = true;
        } else if (arg == "--balls") {
            balls = true;
        } else if (!arg.empty() && arg[0] != '-' && targetImages.empty()) {
            targetImages = arg;
        } else {
            std::cerr << "unknown argument " << arg << std::endl;
            usage(argv[0]);
            return 1;
        }
    }
    // photos of the person to follow: the folder given as argument, else ./res/target if
    // it exists
    if (targetImages.empty() && !noTarget && std::filesystem::is_directory("./res/target"))
        targetImages = "./res/target";
    if (!targetImages.empty() && !std::filesystem::is_directory(targetImages)) {
        std::cerr << "photos folder " << targetImages << " does not exist" << std::endl;
        return 1;
    }
    // a folder without photos is the same as no folder
    const bool emptyFolder = !targetImages.empty() && !hasPhotos(targetImages);
    if (emptyFolder) targetImages.clear();
    // without photos of a person there is nobody to recognize, so the robot follows tennis
    // balls, unless it was asked to follow the first person seen (--no-target)
    const bool ballMode = balls || (targetImages.empty() && !noTarget);

    // everything the app logs goes to the console as before and into a local SQLite file
    // that survives crashes and restarts, ready to be uploaded later. If the file can't be
    // used the app runs anyway, logging to the console only
    LogSession logSession;
    {
        logging::LoggerConfig cfg;
        cfg.deviceId = logging::resolveDeviceId();
        cfg.maxStoreBytes = static_cast<int64_t>(logMaxMb) * 1024 * 1024;
        logSession.logger = std::make_shared<logging::Logger>(std::make_shared<logging::LogStore>(logDb), cfg);
        logging::setDefaultLogger(logSession.logger);
    }

    logging::info("Main", "Start");
    if (ballMode) {
        logging::info("Main", balls ? "tennis ball mode (--balls)"
                      : emptyFolder ? "tennis ball mode: no photos in the photos folder"
                                    : "tennis ball mode: no photos given");
    }

    // without this Ctrl+C would leave the avoidance service ignoring the remote controller
    std::signal(SIGINT, [](int) { Control::stopRequested = true; });
    std::signal(SIGTERM, [](int) { Control::stopRequested = true; });

    unitree::robot::ChannelFactory::Instance()->Init(0, "eth0");

    Control control;
    control.init();
    // give the state subscription time to receive a first message
    std::this_thread::sleep_for(std::chrono::seconds(1));

    control.printStatus();
    if (!control.standup()) {
        // fail-safe: don't start following a robot that isn't standing
        logging::error("Main", "error in standup");
        return 1;
    }
    control.printStatus();

    examples::FollowPerson trick(control, targetImages, debugDir, ballMode, recordDir);
    trick.run();

    //examples::SitStandApproach trick(control);
    //trick.run();

    return 0;
}
