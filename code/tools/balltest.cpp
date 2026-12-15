// Self-test of the tennis ball mode: BallDetector on drawn pictures and BallPlanner with
// a simulated robot that "sees" a ball through the real detector. Unlike faces, a ball
// can be drawn, so the whole chain from picture to speed is tested. Needs only OpenCV,
// no models and no robot.
//
//   balltest [--out DIR]
//
// --out DIR  also writes the pictures of the detector tests (balls found, circled) to DIR
//
// Exit code 0 when all checks pass.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "../src/follow/BallPlanner.h"
#include "../src/ml/BallDetector.h"
#include "../src/tracking/CameraGeometry.h"

using namespace robo::sdk;
using follow::BallPlanner;
using ml::Ball;
using tracking::CameraGeometry;

static int failures = 0;

static void check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok    " : "  FAIL  ") << what << std::endl;
    if (!condition) failures++;
}

static const int W = 1280, H = 720;

// the color of a tennis ball (optic yellow) at a brightness, as BGR
static cv::Scalar felt(int value = 230) {
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(35, 200, value)), bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const auto p = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(p[0], p[1], p[2]);
}

// a living-room floor and wall with a bit of noise
static cv::Mat room() {
    cv::Mat frame(H, W, CV_8UC3, cv::Scalar(140, 150, 160));
    cv::rectangle(frame, cv::Rect(0, H / 2, W, H / 2), cv::Scalar(70, 100, 140), cv::FILLED);
    cv::Mat noise(H, W, CV_8UC3);
    cv::randn(noise, cv::Scalar::all(0), cv::Scalar::all(4));
    cv::add(frame, noise, frame);
    return frame;
}

// a ball with its white seam
static void drawBall(cv::Mat& frame, cv::Point2f center, float radius, float seamShare = 1.0f / 16) {
    cv::circle(frame, center, static_cast<int>(std::lround(radius)), felt(), cv::FILLED, cv::LINE_AA);
    if (radius >= 10) {
        const int seam = std::max(1, static_cast<int>(radius * seamShare));
        cv::ellipse(frame, center + cv::Point2f(-radius * 0.9f, 0), cv::Size(static_cast<int>(radius * 0.8f), static_cast<int>(radius * 0.9f)),
                    0, -60, 60, cv::Scalar(235, 240, 240), seam, cv::LINE_AA);
        cv::ellipse(frame, center + cv::Point2f(radius * 0.9f, 0), cv::Size(static_cast<int>(radius * 0.8f), static_cast<int>(radius * 0.9f)),
                    0, 120, 240, cv::Scalar(235, 240, 240), seam, cv::LINE_AA);
    }
}

// a ball of the planner's size seen from where the robot is (x forward, y left, yaw to the
// left, meters and radians); nothing when it is outside the camera's view or too close
// to be seen. The inverse of CameraGeometry::angle() and BallPlanner::distanceOf()
struct World {
    float x = 0, y = 0, yaw = 0;
    float ballX = 3, ballY = 0;

    float distance() const { return std::hypot(ballX - x, ballY - y); }
    float bearing() const { return CameraGeometry::wrapAngle(std::atan2(ballY - y, ballX - x) - yaw); }

    bool draw(cv::Mat& frame) const {
        const float bearing = this->bearing(), distance = this->distance();
        if (std::abs(bearing) > CameraGeometry::FOV / 2 || distance < 0.3f) return false;
        const float angle = BallPlanner::BALL_DIAMETER / distance;
        const float radius = angle * W / (2 * CameraGeometry::FOV);
        const float cx = (0.5f - bearing / CameraGeometry::FOV) * W;
        drawBall(frame, cv::Point2f(cx, H * 0.6f), radius);
        return true;
    }
};

static std::string outDir;
static int pictureCount = 0;

static void save(const cv::Mat& frame, const std::vector<Ball>& balls, const std::string& name) {
    if (outDir.empty()) return;
    cv::Mat annotated = frame.clone();
    for (const auto& b : balls) cv::circle(annotated, b.center, static_cast<int>(b.radius) + 4, cv::Scalar(0, 0, 255), 2);
    std::filesystem::create_directories(outDir);
    cv::imwrite((std::filesystem::path(outDir) / (std::to_string(++pictureCount) + "-" + name + ".png")).string(), annotated);
}

using Clock = BallPlanner::Clock;

// the most a robot turns while a ball it followed is gone: the turn toward where it was (at
// most the turning limit, fading out over the hold time) and the slow look to the side
// (0.3 rad/s), with a margin
static const float MAX_TURN = BallPlanner::MAX_YAW_SPEED * BallPlanner::HOLD_SECONDS / 2 + 0.3f * BallPlanner::LOST_TURN_SECONDS + 0.1f;

// frames of a simulated ball at the given places
static std::vector<Ball> at(float cx, float radius) {
    Ball b;
    b.center = cv::Point2f(cx, H * 0.6f);
    b.radius = radius;
    b.score = 1;
    return {b};
}

// the radius a ball has at this distance
static float radiusAt(float distance) {
    return BallPlanner::BALL_DIAMETER / distance * W / (2 * CameraGeometry::FOV);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) outDir = argv[++i];
        else {
            std::cerr << "usage: balltest [--out DIR]" << std::endl;
            return 1;
        }
    }
    cv::theRNG().state = 12345;
    ml::BallDetector detector;

    std::cout << "1. the detector finds a ball in a picture" << std::endl;
    {
        cv::Mat frame = room();
        drawBall(frame, cv::Point2f(400, 450), 30);
        const auto balls = detector.detect(frame);
        save(frame, balls, "one-ball");
        check(balls.size() == 1, "one ball, with its seam, is one ball (found " + std::to_string(balls.size()) + ")");
        if (balls.size() == 1) {
            check(cv::norm(balls[0].center - cv::Point2f(400, 450)) < 3, "its center is right");
            check(std::abs(balls[0].radius - 30) < 4.5f, "its radius is right (" + std::to_string(balls[0].radius) + ")");
        }
    }
    {
        cv::Mat frame = room();
        drawBall(frame, cv::Point2f(900, 500), 5);
        const auto balls = detector.detect(frame);
        save(frame, balls, "far-ball");
        check(balls.size() == 1, "a ball about 2 m away (radius 5) is found");
    }
    {
        cv::Mat frame = room();
        drawBall(frame, cv::Point2f(300, 450), 12);
        drawBall(frame, cv::Point2f(700, 480), 40);
        const auto balls = detector.detect(frame);
        save(frame, balls, "two-balls");
        check(balls.size() == 2, "two balls are two balls");
        check(balls.size() == 2 && balls[0].radius > balls[1].radius, "the biggest (nearest) comes first");
    }
    {
        cv::Mat dim = room();
        cv::circle(dim, cv::Point2f(500, 450), 25, felt(110), cv::FILLED, cv::LINE_AA);
        check(detector.detect(dim).size() == 1, "a ball in the shade is found");
    }

    {
        // every size from far to close, with a fine seam (3% of the diameter, like the real
        // thing) and a heavy one (2.7 times that, a stress test, only up to radius 50, a
        // ball at 0.4 m: closer than the stopping distance it is not followed anyway): a
        // ball must not vanish on the way
        std::string missed;
        for (const float seamShare : {1.0f / 16, 1.0f / 8}) {
            for (const float radius : {4.0f, 5.0f, 8.0f, 12.0f, 20.0f, 30.0f, 36.0f, 38.0f, 42.0f, 50.0f, 60.0f, 80.0f}) {
                if (seamShare > 0.1f && radius > 50) continue;
                cv::Mat frame = room();
                drawBall(frame, cv::Point2f(640, 430), radius, seamShare);
                const auto balls = detector.detect(frame);
                const bool ok = balls.size() == 1 && cv::norm(balls[0].center - cv::Point2f(640, 430)) < 3 && std::abs(balls[0].radius - radius) < 0.2f * radius + 1;
                if (!ok) {
                    missed += " r=" + std::to_string(static_cast<int>(radius)) + (seamShare > 0.1f ? "(heavy seam)" : "") + ":" + std::to_string(balls.size());
                    save(frame, balls, "missed-r" + std::to_string(static_cast<int>(radius)));
                }
            }
        }
        check(missed.empty(), "a ball of every size from radius 4 to 80 is found once, right where it is" + (missed.empty() ? "" : " - not:" + missed));
    }

    std::cout << "2. other things are not balls" << std::endl;
    {
        check(detector.detect(room()).empty(), "an empty room has none");
        cv::Mat frame = room();
        cv::circle(frame, cv::Point(300, 450), 30, cv::Scalar(30, 30, 200), cv::FILLED, cv::LINE_AA);   // red
        cv::circle(frame, cv::Point(500, 450), 30, cv::Scalar(200, 60, 30), cv::FILLED, cv::LINE_AA);   // blue
        cv::circle(frame, cv::Point(700, 450), 30, cv::Scalar(240, 240, 240), cv::FILLED, cv::LINE_AA); // white
        cv::circle(frame, cv::Point(900, 450), 2, felt(), cv::FILLED);                                   // a speck
        cv::rectangle(frame, cv::Rect(1000, 420, 80, 60), felt(), cv::FILLED);                           // a yellow box
        cv::rectangle(frame, cv::Rect(100, 300, 200, 12), felt(), cv::FILLED);                           // a yellow stripe
        const auto balls = detector.detect(frame);
        save(frame, balls, "not-balls");
        check(balls.empty(), "red, blue and white circles, a speck, a yellow box and a stripe: none (found " + std::to_string(balls.size()) + ")");
        check(detector.detect(cv::Mat()).empty(), "an empty image has none");
        check(detector.detect(cv::Mat(H, W, CV_8UC1, cv::Scalar(200))).empty(), "a gray image has none");
    }

    std::cout << "3. the distance from the size" << std::endl;
    {
        for (float meters : {0.6f, 1.0f, 2.0f}) {
            const float estimated = BallPlanner::distanceOf(radiusAt(meters), W);
            check(std::abs(estimated - meters) < 0.02f, std::to_string(meters).substr(0, 3) + " m is estimated as " + std::to_string(estimated).substr(0, 4));
        }
        check(BallPlanner::distanceOf(10, W) > BallPlanner::distanceOf(20, W), "a smaller ball is farther away");
    }

    std::cout << "4. the planner" << std::endl;
    const auto t0 = Clock::now();
    const auto frameTime = [&](int n) { return t0 + std::chrono::milliseconds(100 * n); };
    {
        BallPlanner planner;
        const auto ball = at(W / 2.0f, radiusAt(2.0f));
        bool movedEarly = false;
        for (int i = 0; i < BallPlanner::CONFIRM_FRAMES - 1; i++) {
            const auto& s = planner.step(ball, W, frameTime(i));
            if (s.x != 0 || s.z != 0 || s.phase != BallPlanner::Phase::Waiting) movedEarly = true;
        }
        check(!movedEarly, "stands still until the ball was seen " + std::to_string(BallPlanner::CONFIRM_FRAMES) + " frames in a row");
        const auto& s = planner.step(ball, W, frameTime(BallPlanner::CONFIRM_FRAMES));
        check(s.phase == BallPlanner::Phase::Following && s.x > 0, "then follows it");
        check(std::abs(s.distance - 2.0f) < 0.05f, "and knows it is 2 m away");
        check(s.z == 0, "straight ahead: no turning");
        check(s.x <= BallPlanner::MAX_FORWARD_SPEED, "within the speed limit");
    }
    {
        // a stray blob that jumps around is never confirmed
        BallPlanner planner;
        bool moved = false;
        for (int i = 0; i < 12; i++) {
            const auto& s = planner.step(at(i % 2 ? 200.0f : 1000.0f, 20), W, frameTime(i));
            if (s.x != 0 || s.z != 0) moved = true;
        }
        check(!moved, "a blob that jumps between two places is not followed");
        moved = false;
        for (int i = 0; i < 40; i++) {
            // seen once a second
            const auto& s = planner.step(i % 10 == 0 ? at(640, 20) : std::vector<Ball>(), W, frameTime(20 + i));
            if (s.x != 0 || s.z != 0) moved = true;
        }
        check(!moved, "nor one that is seen only once a second");
    }
    {
        // a detector that flickers: a ball it misses now and then is still confirmed, and
        // once followed the robot does not stop for the frames it is missed in
        BallPlanner planner;
        const auto ball = at(W / 2.0f, radiusAt(2.0f));
        int firstFollowing = -1, stopsAfter = 0;
        for (int i = 0; i < 30; i++) {
            const bool seen = i % 2 == 0;
            const auto& s = planner.step(seen ? ball : std::vector<Ball>(), W, frameTime(i));
            if (s.phase == BallPlanner::Phase::Following && firstFollowing < 0) firstFollowing = i;
            if (firstFollowing >= 0 && s.x == 0 && s.z == 0) stopsAfter++;
        }
        check(firstFollowing >= 0 && firstFollowing <= 6, "a ball seen every other frame is confirmed anyway (after " + std::to_string(firstFollowing) + " frames)");
        check(stopsAfter == 0, "and then followed without stopping for the frames it is missed in");
        BallPlanner slow;
        for (int i = 0; i < 4; i++) slow.step(i == 1 ? ball : std::vector<Ball>(), W, frameTime(i));
        check(slow.phase() == BallPlanner::Phase::Waiting, "a ball seen once, then not for longer than " + std::to_string(BallPlanner::CONFIRM_GAP_SECONDS).substr(0, 3) + " s, has to start over");
    }
    {
        const auto follow = [&](float cx, float radius) {
            BallPlanner planner;
            BallPlanner::Step last;
            for (int i = 0; i <= BallPlanner::CONFIRM_FRAMES; i++) last = planner.step(at(cx, radius), W, frameTime(i));
            return last;
        };
        const auto left = follow(W * 0.35f, radiusAt(2.0f));
        check(left.z > 0 && left.bearing > 0, "a ball on the left: turns left (positive yaw)");
        const auto right = follow(W * 0.65f, radiusAt(2.0f));
        check(right.z < 0 && right.bearing < 0, "a ball on the right: turns right");
        check(std::abs(left.z + right.z) < 1e-4f && std::abs(left.x - right.x) < 1e-4f, "left and right are mirror images");
        const auto aside = follow(W * 0.05f, radiusAt(2.0f));
        check(aside.x == 0 && aside.z > 0, "a ball far to the side: turns on the spot first");
        check(aside.z <= BallPlanner::MAX_YAW_SPEED, "within the turning limit");
        const auto slight = follow(W * 0.42f, radiusAt(2.0f));
        check(slight.x > 0 && slight.x < follow(W * 0.5f, radiusAt(2.0f)).x, "slightly off to the side: walks, but slower");
        const auto farBall = follow(W / 2.0f, radiusAt(2.4f));
        check(farBall.x > 0 && farBall.x <= BallPlanner::MAX_FORWARD_SPEED, "a far ball: walks, within the speed limit");
        const auto near = follow(W / 2.0f, radiusAt(BallPlanner::STOP_DISTANCE));
        check(near.x == 0, "at the stopping distance: stands still");
        const auto tooNear = follow(W / 2.0f, radiusAt(0.3f));
        check(tooNear.x == 0, "closer than that: never walks backward or on");
        check(near.phase == BallPlanner::Phase::Following, "and keeps watching the ball");
    }
    {
        // a ball that leaves the picture: the robot does not stop at once (the detector may
        // only have missed it), it goes on toward where the ball must be, then looks for it on
        // the side it left, then stands still
        for (const float side : {0.1f, 0.9f}) {
            BallPlanner planner;
            int n = 0;
            for (; n <= BallPlanner::CONFIRM_FRAMES; n++) planner.step(at(W * side, radiusAt(1.5f)), W, frameTime(n));
            const std::string name = std::string("the ball left on the ") + (side < 0.5f ? "left" : "right");
            const auto& first = planner.step({}, W, frameTime(n++));
            check(first.phase == BallPlanner::Phase::Following && !first.visible && (side < 0.5f) == (first.z > 0) && first.z != 0,
                  name + ": still following, turning on toward it");
            check(first.x == 0, "  not walking, it is far to the side");

            float turned = std::abs(first.z) * 0.1f;
            int holding = 1, searching = 0;
            bool backToWaiting = false, searchTurnsTheRightWay = true, slowSearch = true;
            BallPlanner::Step s;
            for (int i = 0; i < 60; i++) {
                s = planner.step({}, W, frameTime(n++));
                turned += std::abs(s.z) * 0.1f;
                if (s.phase == BallPlanner::Phase::Following && !s.visible && searching == 0) holding++;
                if (s.phase == BallPlanner::Phase::Lost) {
                    searching++;
                    searchTurnsTheRightWay = searchTurnsTheRightWay && (side < 0.5f) == (s.z > 0) && s.z != 0;
                    slowSearch = slowSearch && std::abs(s.z) < BallPlanner::MAX_YAW_SPEED && s.x == 0;
                }
                if (s.phase == BallPlanner::Phase::Waiting && !backToWaiting) {
                    backToWaiting = true;
                    check(std::abs(holding * 0.1f - BallPlanner::HOLD_SECONDS) < 0.15f, "  it went on for " + std::to_string(BallPlanner::HOLD_SECONDS).substr(0, 3) + " s (" + std::to_string(holding) + " frames)");
                    check(std::abs(searching * 0.1f - BallPlanner::LOST_TURN_SECONDS) < 0.15f, "  then looked for it for " + std::to_string(BallPlanner::LOST_TURN_SECONDS).substr(0, 3) + " s (" + std::to_string(searching) + " frames)");
                }
            }
            check(searchTurnsTheRightWay && slowSearch, "  looking toward that side, slowly, without walking");
            check(backToWaiting && s.phase == BallPlanner::Phase::Waiting && s.x == 0 && s.z == 0, "  then it stands still and waits");
            check(turned < MAX_TURN, "  having turned only a little (" + std::to_string(turned).substr(0, 4) + " rad)");
        }
    }
    {
        // a ball that vanishes in the middle of the picture was reached, covered or picked
        // up, it did not leave sideways: no turning to look for it. The robot may still
        // close the rest of the way to the stopping distance, never past it
        for (const float cx : {W * 0.5f, W * 0.56f, W * 0.44f}) {
            BallPlanner planner;
            int n = 0;
            for (; n <= BallPlanner::CONFIRM_FRAMES; n++) planner.step(at(cx, radiusAt(0.6f)), W, frameTime(n));
            float walked = 0, searchTurn = 0;
            bool lostSeen = false;
            BallPlanner::Step s;
            for (int i = 0; i < 40; i++) {
                s = planner.step({}, W, frameTime(n++));
                walked += s.x * 0.1f;
                if (s.phase == BallPlanner::Phase::Lost) {
                    lostSeen = true;
                    searchTurn += std::abs(s.z);
                }
            }
            const std::string where = "a ball that vanishes at x=" + std::to_string(static_cast<int>(cx)) + " of " + std::to_string(W);
            check(walked <= 0.6f - BallPlanner::STOP_DISTANCE + 0.01f, where + ": never walks past the stopping distance (" + std::to_string(walked).substr(0, 5) + " m)");
            check(lostSeen && searchTurn == 0 && s.phase == BallPlanner::Phase::Waiting && s.x == 0 && s.z == 0, "  no search to a side: it stands still, then waits");
        }
    }
    {
        // flicker: the ball is back before the search ends, no new confirmation needed
        BallPlanner planner;
        int n = 0;
        BallPlanner::Step before;
        for (; n <= BallPlanner::CONFIRM_FRAMES; n++) before = planner.step(at(W * 0.6f, radiusAt(1.5f)), W, frameTime(n));
        const BallPlanner::Step missed = planner.step({}, W, frameTime(n++));
        check(missed.phase == BallPlanner::Phase::Following && !missed.visible && missed.x > 0.7f * before.x && missed.z * before.z > 0,
              "a ball that is missed for one frame: the robot goes on as it did, not stopping");
        const auto& again = planner.step(at(W * 0.61f, radiusAt(1.5f)), W, frameTime(n++));
        check(again.phase == BallPlanner::Phase::Following && again.visible && again.x > 0, "and follows it again at once");

        // a longer hole: slower and slower, but still on its way when the ball is back
        float lastX = before.x;
        bool slower = true, following = true;
        for (int i = 0; i < 6; i++) {
            const auto& hole = planner.step({}, W, frameTime(n++));
            slower = slower && hole.x < lastX;
            following = following && hole.phase == BallPlanner::Phase::Following && hole.x > 0;
            lastX = hole.x;
        }
        const auto& back = planner.step(at(W * 0.55f, radiusAt(1.2f)), W, frameTime(n++));
        check(following && slower, "a ball not detected for 0.6 s: the robot keeps going toward it, slower and slower");
        check(back.phase == BallPlanner::Phase::Following && back.visible && back.x > 0, "and when it is detected again it is the same ball, followed without a pause");
    }
    {
        // the robot turned while the ball was not detected: it is expected where the turning
        // puts it, even when that is far from where it was last seen. A ball far to the side,
        // missed for 2 s (the 0.3 rad/s search turn shifts it by about as much as a quarter of the picture)
        World w;
        w.ballX = 1.2f;
        w.ballY = 1.6f;
        BallPlanner planner;
        const auto sim = [&](bool visible, int n) {
            std::vector<Ball> balls;
            const float bearing = w.bearing(), distance = w.distance();
            if (visible && std::abs(bearing) < CameraGeometry::FOV / 2) {
                Ball b;
                b.center = cv::Point2f((0.5f - bearing / CameraGeometry::FOV) * W, H * 0.6f);
                b.radius = radiusAt(distance);
                b.score = 1;
                balls.push_back(b);
            }
            const auto s = planner.step(balls, W, frameTime(n));
            w.yaw += s.z * 0.1f;
            w.x += std::cos(w.yaw) * s.x * 0.1f;
            w.y += std::sin(w.yaw) * s.x * 0.1f;
            return s;
        };
        int n = 0;
        for (; n < 5; n++) sim(true, n);
        const float seenAt = w.bearing();
        for (int i = 0; i < 24; i++) sim(false, n++);
        const float expectedShift = std::abs(seenAt - w.bearing()) / CameraGeometry::FOV * W;
        const auto s = sim(true, n++);
        check(expectedShift > 0.25f * W, "(the ball is " + std::to_string(static_cast<int>(expectedShift)) + " px from where it was last seen, a quarter of the picture is " + std::to_string(W / 4) + ")");
        check(s.phase == BallPlanner::Phase::Following && s.visible, "a ball missed for 2.4 s while the robot turned toward it is the same ball when it is seen again");
    }
    {
        // after the remote controller drove, it is not known where the ball is any more:
        // the robot must not go on toward where it was
        BallPlanner planner;
        int n = 0;
        BallPlanner::Step before;
        for (; n <= BallPlanner::CONFIRM_FRAMES; n++) before = planner.step(at(W * 0.6f, radiusAt(1.5f)), W, frameTime(n));
        planner.pause();
        const auto& s = planner.step({}, W, frameTime(n++));
        check(before.x > 0 && s.x == 0 && s.phase == BallPlanner::Phase::Lost, "after the remote controller drove and the ball is not seen: no walking toward where it was, looking instead");
    }
    {
        // a stray blob doesn't take the robot away from the ball
        BallPlanner planner;
        int n = 0;
        BallPlanner::Step s;
        std::vector<Ball> both = at(W / 2.0f, radiusAt(1.5f));
        both.push_back(at(W * 0.9f, radiusAt(1.0f))[0]);
        for (; n < 6; n++) s = planner.step(at(W / 2.0f, radiusAt(1.5f)), W, frameTime(n));
        for (; n < 12; n++) s = planner.step(both, W, frameTime(n));
        check(s.phase == BallPlanner::Phase::Following && std::abs(s.bearing) < 0.05f, "a bigger blob elsewhere does not pull the robot from the ball it follows");
        // only the other one left: the ball is lost for now, the robot goes on toward where it
        // was (straight ahead) and never turns to the blob, which would have to be confirmed again
        float turnedToBlob = 0;
        const float patience = BallPlanner::HOLD_SECONDS + BallPlanner::LOST_TURN_SECONDS;
        for (int i = 0; i < static_cast<int>(patience * 10) - 1; i++) turnedToBlob += std::abs(planner.step(at(W * 0.9f, radiusAt(1.0f)), W, frameTime(n++)).z);
        check(turnedToBlob < 1e-3f, "when the ball is gone the robot does not rush to the other blob");
    }
    {
        // time not driven doesn't count
        BallPlanner planner;
        int n = 0;
        for (; n <= BallPlanner::CONFIRM_FRAMES; n++) planner.step(at(W * 0.3f, radiusAt(1.5f)), W, frameTime(n));
        planner.step({}, W, frameTime(n++));
        planner.pause();
        const auto& s = planner.step({}, W, frameTime(n + 600));
        check(s.phase == BallPlanner::Phase::Lost, "after the remote controller was used the search goes on where it was");
        const auto& stalled = planner.step({}, W, frameTime(n + 1200));
        check(stalled.phase == BallPlanner::Phase::Lost, "a camera that stalled for a minute counts as half a second at most");
    }
    {
        BallPlanner planner;
        int n = 0;
        for (; n <= BallPlanner::CONFIRM_FRAMES; n++) planner.step(at(W / 2.0f, radiusAt(2.0f)), W, frameTime(n));
        planner.reset();
        const auto& s = planner.step(at(W / 2.0f, radiusAt(2.0f)), W, frameTime(n++));
        check(s.phase == BallPlanner::Phase::Waiting && s.x == 0 && s.z == 0, "after a reset the ball has to be confirmed again");
        BallPlanner broken;
        const auto& none = broken.step(at(100, 20), 0, frameTime(0));
        check(none.x == 0 && none.z == 0, "a frame without width does nothing");
    }

    std::cout << "5. the robot follows a ball it sees through the detector" << std::endl;
    // a simulated robot: the ball is drawn into the camera frame from where the robot is,
    // found by the real detector, and the planner's speeds move the robot
    const auto run = [&](World world, int seconds, float ballSpeedX, float ballSpeedY, bool saveFrames, const std::function<bool(int)>& missed = nullptr) {
        struct Result { float distance, bearing, minX, maxX, maxZ, travelled, idleFar; bool stoppedAtEnd; bool everSaw; } r {};
        r.minX = 1e9f;
        r.maxX = -1e9f;
        BallPlanner planner;
        BallPlanner::Step step;
        float lastMotion = 0;
        for (int i = 0; i < seconds * 10; i++) {
            cv::Mat frame = room();
            const bool seen = world.draw(frame);
            // a frame the detector misses the ball in (no detection, whatever is drawn)
            const auto balls = missed && missed(i) ? std::vector<Ball>() : detector.detect(frame);
            r.everSaw = r.everSaw || !balls.empty();
            step = planner.step(balls, W, frameTime(i));
            if (saveFrames && i % 50 == 0) save(frame, balls, "sim-" + std::to_string(i));
            (void) seen;
            r.minX = std::min(r.minX, step.x);
            r.maxX = std::max(r.maxX, step.x);
            r.maxZ = std::max(r.maxZ, std::abs(step.z));
            if (step.x == 0 && step.z == 0 && world.distance() > 0.8f) r.idleFar += 0.1f;
            // the robot moves like it was told, the ball may roll
            const float dt = 0.1f;
            world.yaw += step.z * dt;
            world.x += std::cos(world.yaw) * step.x * dt;
            world.y += std::sin(world.yaw) * step.x * dt;
            r.travelled += step.x * dt;
            world.ballX += ballSpeedX * dt;
            world.ballY += ballSpeedY * dt;
            lastMotion = (step.x != 0 || step.z != 0) ? i * 0.1f : lastMotion;
        }
        r.distance = world.distance();
        r.bearing = world.bearing();
        r.stoppedAtEnd = lastMotion < seconds - 2.0f;
        return r;
    };
    {
        World w;
        w.ballX = 2.2f;
        w.ballY = 0.0f;
        const auto r = run(w, 40, 0, 0, true);
        check(r.everSaw, "the ball in front of the robot is seen");
        check(r.distance > 0.4f && r.distance < 0.65f, "it ends up in front of the ball, not on it (" + std::to_string(r.distance).substr(0, 4) + " m)");
        check(std::abs(r.bearing) < 0.1f, "facing it (" + std::to_string(r.bearing) + " rad)");
        check(r.minX >= 0 && r.maxX <= BallPlanner::MAX_FORWARD_SPEED + 1e-4f, "never backward, never over the speed limit");
        check(r.stoppedAtEnd, "and stands still there");
    }
    {
        World w;
        w.ballX = 1.8f;
        w.ballY = 1.0f;
        const auto r = run(w, 40, 0, 0, false);
        check(r.distance > 0.4f && r.distance < 0.65f && std::abs(r.bearing) < 0.1f, "a ball to the left: turns and walks up to it (" + std::to_string(r.distance).substr(0, 4) + " m)");
        check(r.maxZ <= BallPlanner::MAX_YAW_SPEED + 1e-4f, "within the turning limit");
    }
    {
        World w;
        w.ballX = 1.8f;
        w.ballY = -1.0f;
        const auto r = run(w, 40, 0, 0, false);
        check(r.distance > 0.4f && r.distance < 0.65f && std::abs(r.bearing) < 0.1f, "a ball to the right: the same (" + std::to_string(r.distance).substr(0, 4) + " m)");
    }
    {
        World w;
        w.ballX = 2.0f;
        w.ballY = 0.0f;
        const auto r = run(w, 60, 0.05f, 0.05f, false);
        check(r.distance > 0.4f && r.distance < 0.75f && std::abs(r.bearing) < 0.15f, "a ball that rolls slowly away is kept (" + std::to_string(r.distance).substr(0, 4) + " m)");
    }
    {
        // a detector that misses the ball in 3 of 5 frames, in bursts of 3 (0.3 s): the robot
        // must not stand around, it has to get to the ball like it does with a steady detector
        for (const float ballY : {0.0f, 1.0f}) {
            World w;
            w.ballX = 2.2f;
            w.ballY = ballY;
            const auto r = run(w, 40, 0, 0, false, [](int frame) { return frame % 5 >= 2; });
            check(r.distance > 0.4f && r.distance < 0.65f && std::abs(r.bearing) < 0.1f, std::string("a ball that is missed in 3 of 5 frames") + (ballY ? " (to the left)" : "") + ": still reached (" + std::to_string(r.distance).substr(0, 4) + " m)");
            check(r.idleFar < 1.0f, "  without standing around on the way (" + std::to_string(r.idleFar).substr(0, 3) + " s)");
            check(r.minX >= 0 && r.maxX <= BallPlanner::MAX_FORWARD_SPEED + 1e-4f && r.maxZ <= BallPlanner::MAX_YAW_SPEED + 1e-4f, "  and within the limits");
        }
    }
    {
        World w;
        w.ballX = -2.0f;
        w.ballY = 0.0f;
        const auto r = run(w, 20, 0, 0, false);
        check(!r.everSaw && r.travelled == 0 && r.maxZ == 0, "a ball behind the robot is not seen, the robot stays where it is");
    }
    {
        World w;
        w.ballX = 2.0f;
        w.ballY = 1.5f;
        // the ball is only visible at first, then it is taken away: the robot must not keep walking
        BallPlanner planner;
        float travelled = 0;
        int n = 0;
        for (; n < 30; n++) {
            cv::Mat frame = room();
            w.draw(frame);
            const auto& s = planner.step(detector.detect(frame), W, frameTime(n));
            w.yaw += s.z * 0.1f;
            w.x += std::cos(w.yaw) * s.x * 0.1f;
            w.y += std::sin(w.yaw) * s.x * 0.1f;
        }
        float lastMotion = 0;
        for (; n < 80; n++) {
            const auto& s = planner.step(detector.detect(room()), W, frameTime(n));
            travelled += s.x * 0.1f;
            w.yaw += s.z * 0.1f;
            if (s.x != 0 || s.z != 0) lastMotion = (n - 30) * 0.1f;
        }
        const float bound = BallPlanner::MAX_FORWARD_SPEED * BallPlanner::HOLD_SECONDS / 2 + 1e-3f;
        check(travelled <= bound, "a ball that is picked up: the robot goes on for a moment at most (" + std::to_string(travelled).substr(0, 4) + " m of at most " + std::to_string(bound).substr(0, 4) + ")");
        check(lastMotion <= BallPlanner::HOLD_SECONDS + BallPlanner::LOST_TURN_SECONDS + 0.2f && planner.phase() == BallPlanner::Phase::Waiting, "then it stands still (last moved " + std::to_string(lastMotion).substr(0, 3) + " s after) and waits for the next ball");
    }

    std::cout << "6. the trained model: the parts that don't need one" << std::endl;
    {
        check(ml::BallDetector::predictionCount(640) == 8400 && ml::BallDetector::predictionCount(1280) == 33600,
              "a YOLO model gives 8400 predictions at 640 and 33600 at 1280");

        // a frame is fitted into the square without stretching it: scaled, centered, gray borders
        cv::Mat frame(H, W, CV_8UC3, cv::Scalar(10, 20, 30));
        cv::rectangle(frame, cv::Rect(600, 300, 20, 20), cv::Scalar(255, 255, 255), cv::FILLED);
        ml::BallDetector::Letterbox box;
        const cv::Mat boxed = ml::BallDetector::letterbox(frame, 640, box);
        check(boxed.size() == cv::Size(640, 640) && boxed.type() == CV_8UC3, "the model input is square, 3 channels");
        check(std::abs(box.scale - 0.5f) < 1e-6f && box.pad == cv::Point2f(0, 140), "a 1280x720 frame is scaled by 0.5 and padded 140 px top and bottom");
        check(boxed.at<cv::Vec3b>(10, 300) == cv::Vec3b(114, 114, 114), "the padding is the gray YOLO is trained with");
        check(boxed.at<cv::Vec3b>(320, 100) == cv::Vec3b(10, 20, 30), "the picture is not stretched or shifted");
        check(boxed.at<cv::Vec3b>(140 + 155, 305)[0] > 200, "a marker lands where scale and padding say (300..310, 290..300)");

        // a model output with known predictions, in the model's pixels (640 square)
        struct Prediction { float x, y, w, h, score; };
        const std::vector<Prediction> predictions = {
            {320, 320, 40, 40, 0.90f},   // a ball in the middle of the picture: frame (640, 360), radius 40
            {322, 320, 40, 40, 0.80f},   // the same ball again, slightly off: has to go
            {100, 200, 20, 20, 0.60f},   // another one, frame (200, 120), radius 20
            {500, 400, 30, 30, 0.20f},   // not sure enough
        };
        const int N = 8400;
        const auto output = [&](bool attributesFirst) {
            const int sizes[3] = {1, attributesFirst ? 5 : N, attributesFirst ? N : 5};
            cv::Mat out(3, sizes, CV_32F, cv::Scalar(0));
            float* data = out.ptr<float>();
            for (size_t i = 0; i < predictions.size(); i++) {
                const float values[5] = {predictions[i].x, predictions[i].y, predictions[i].w, predictions[i].h, predictions[i].score};
                for (int a = 0; a < 5; a++) data[attributesFirst ? a * N + static_cast<int>(i) : static_cast<int>(i) * 5 + a] = values[a];
            }
            return out;
        };
        for (const bool attributesFirst : {true, false}) {
            const auto balls = ml::BallDetector::decode(output(attributesFirst), box, 0.35f, 0.45f);
            const std::string layout = attributesFirst ? "1 x 5 x 8400" : "1 x 8400 x 5";
            check(balls.size() == 2, "output " + layout + ": two balls (the double and the unsure one are gone), found " + std::to_string(balls.size()));
            if (balls.size() == 2) {
                check(cv::norm(balls[0].center - cv::Point2f(640, 360)) < 0.01 && std::abs(balls[0].radius - 40) < 0.01f && std::abs(balls[0].score - 0.9f) < 1e-5f,
                      "  the first is where the letterbox says: (640, 360), radius 40, score 0.9");
                check(cv::norm(balls[1].center - cv::Point2f(200, 120)) < 0.01 && std::abs(balls[1].radius - 20) < 0.01f, "  and the second at (200, 120), radius 20");
            }
        }
        {
            // the stock COCO model: 4 + 80 attributes, only "sports ball" (class 32) is a ball, a
            // person scoring higher on the same spot is not
            const int sizes[3] = {1, 84, N};
            cv::Mat coco(3, sizes, CV_32F, cv::Scalar(0));
            float* data = coco.ptr<float>();
            for (int a = 0; a < 4; a++) data[a * N + 0] = std::vector<float>{320, 320, 40, 40}[a];
            data[4 * N + 0] = 0.95f;            // class 0, person
            data[(4 + 32) * N + 0] = 0.80f;     // class 32, sports ball
            for (int a = 0; a < 4; a++) data[a * N + 1] = std::vector<float>{100, 200, 60, 60}[a];
            data[4 * N + 1] = 0.99f;            // a person only
            const auto balls = ml::BallDetector::decode(coco, box, 0.35f, 0.45f);
            check(balls.size() == 1 && std::abs(balls[0].score - 0.8f) < 1e-5f && cv::norm(balls[0].center - cv::Point2f(640, 360)) < 0.01,
                  "a 80-class COCO output: the sports ball is found, the person is not (found " + std::to_string(balls.size()) + ")");
        }
        const int wrong4[3] = {1, 4, N};
        const int wrongBatch[3] = {2, 5, N};
        check(ml::BallDetector::decode(cv::Mat(3, wrong4, CV_32F, cv::Scalar(1)), box, 0.35f, 0.45f).empty(), "an output without a score is not used");
        check(ml::BallDetector::decode(cv::Mat(3, wrongBatch, CV_32F, cv::Scalar(1)), box, 0.35f, 0.45f).empty(), "nor one with a batch of 2");
        check(ml::BallDetector::decode(cv::Mat(5, N, CV_32F, cv::Scalar(1)), box, 0.35f, 0.45f).empty(), "nor a flat one");
        check(ml::BallDetector::decode(cv::Mat(), box, 0.35f, 0.45f).empty(), "nor an empty one");
        check(ml::BallDetector::decode(cv::Mat(3, std::vector<int>{1, 5, N}.data(), CV_8U, cv::Scalar(1)), box, 0.35f, 0.45f).empty(), "nor one that is not float");
    }
    {
        // no model, or one that can't be used: the color detection takes over, never nothing
        namespace fs = std::filesystem;
        const fs::path folder = fs::temp_directory_path() / ("balltest-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(folder / "none");
        fs::create_directories(folder / "broken");
        std::ofstream((folder / "broken" / ml::BallDetector::MODEL_FILE).string()) << "this is not a model";

        cv::Mat frame = room();
        drawBall(frame, cv::Point2f(500, 450), 30);
        for (const char* name : {"none", "broken"}) {
            ml::BallDetector fallback;
            const bool loaded = fallback.loadModel((folder / name).string());
            check(!loaded && !fallback.usesModel() && fallback.description() == "color", std::string(name) + " model: not used, color detection says so");
            check(fallback.detect(frame).size() == 1, std::string("  and it still finds the ball"));
        }
        std::error_code ignored;
        fs::remove_all(folder, ignored);
    }

    if (failures) {
        std::cout << "\n" << failures << " check(s) FAILED" << std::endl;
        return 1;
    }
    std::cout << "\nall checks passed" << std::endl;
    return 0;
}
