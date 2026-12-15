#include "BallPlanner.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include "opencv2/imgproc.hpp"
#include "../tracking/CameraGeometry.h"

using namespace robo::sdk::follow;
using robo::sdk::tracking::CameraGeometry;
namespace ml = robo::sdk::ml;

// rad/s of turning per rad of bearing, and m/s of walking per m of distance beyond STOP_DISTANCE
static constexpr float TURN_GAIN = 1.0f;
static constexpr float DISTANCE_GAIN = 0.5f;
// a ball this close to straight ahead (rad) is not turned toward, the robot would twitch
static constexpr float BEARING_DEADBAND = 0.04f;
// beyond this angle (rad) the robot turns on the spot first, closer to straight ahead it
// walks too, the more slowly the farther off the ball is
static constexpr float TURN_FIRST_ANGLE = 0.5f;
// a ball closer than this (fraction of the frame width) to where the ball followed was last
// seen is that ball
static constexpr float SAME_BALL_GATE = 0.25f;
// yaw speed (rad/s) while looking for a ball that left the picture
static constexpr float LOST_TURN_SPEED = 0.3f;
// a ball is only looked for to a side when it was this far (rad) off the middle of the
// picture when it was last seen. One in the middle was reached, covered or picked up, it
// didn't leave sideways, and turning away from it would be a guess
static constexpr float LOST_SIDE_ANGLE = 0.35f;
// a step longer than this (a stalled camera) only counts as this much
static constexpr float MAX_STEP_SECONDS = 0.5f;
// a ball is never expected closer than this (m) while it is not seen, it keeps the size
// estimate finite
static constexpr float MIN_EXPECTED_DISTANCE = 0.1f;

// speeds toward a ball at this bearing (rad, positive = left) and distance (m)
static void approach(float bearing, float distance, float& x, float& z) {
    x = z = 0;
    if (std::abs(bearing) >= BEARING_DEADBAND)
        z = std::clamp(TURN_GAIN * bearing, -BallPlanner::MAX_YAW_SPEED, BallPlanner::MAX_YAW_SPEED);
    // never backward, and not at all when the ball is not roughly ahead
    if (std::abs(bearing) < TURN_FIRST_ANGLE && distance > BallPlanner::STOP_DISTANCE) {
        const float ahead = 1 - std::abs(bearing) / TURN_FIRST_ANGLE;
        x = std::clamp(DISTANCE_GAIN * (distance - BallPlanner::STOP_DISTANCE), 0.0f, BallPlanner::MAX_FORWARD_SPEED) * ahead;
    }
}

const char* BallPlanner::phaseName(Phase phase) {
    switch (phase) {
        case Phase::Waiting: return "waiting for a ball";
        case Phase::Following: return "following the ball";
        case Phase::Lost: return "ball lost";
    }
    return "?";
}

float BallPlanner::distanceOf(float radius, int frameWidth) {
    // the angle the ball covers, with the same linear picture-to-angle model as the people
    const float angle = std::max(2 * radius / std::max(frameWidth, 1) * CameraGeometry::FOV, 1e-3f);
    return BALL_DIAMETER / angle;
}

const ml::Ball* BallPlanner::pick(const std::vector<ml::Ball>& balls, int frameWidth, bool& matched) const {
    matched = false;
    const ml::Ball* best = nullptr;
    if (hasTracked) {
        float closest = SAME_BALL_GATE * frameWidth;
        for (const auto& ball : balls) {
            const float distance = static_cast<float>(cv::norm(ball.center - tracked.center));
            if (distance < closest) {
                closest = distance;
                best = &ball;
            }
        }
        if (best) {
            matched = true;
            return best;
        }
    }
    // once a ball is being followed no other one takes over, a stray blob elsewhere in the
    // picture must not pull the robot away. The ball has to be lost first
    if (current.phase != Phase::Waiting) return nullptr;
    for (const auto& ball : balls) {
        if (!best || ball.radius > best->radius) best = &ball;
    }
    return best;
}

void BallPlanner::advance(float x, float z, float dt, int frameWidth) {
    tracked.center.x += CameraGeometry::pixelShift(z * dt, frameWidth);
    const float distance = distanceOf(tracked.radius, frameWidth);
    tracked.radius *= distance / std::max(distance - x * dt, MIN_EXPECTED_DISTANCE);
}

void BallPlanner::forget() {
    hasTracked = false;
    seenInARow = 0;
    unseenSeconds = 0;
}

const BallPlanner::Step& BallPlanner::step(const std::vector<ml::Ball>& balls, int frameWidth, Clock::time_point now) {
    const Phase previous = current.phase;
    const bool engaged = previous != Phase::Waiting;
    const float dt = counted ? std::clamp(std::chrono::duration<float>(now - lastTime).count(), 0.0f, MAX_STEP_SECONDS) : 0.0f;
    lastTime = now;
    counted = true;

    // The robot did what the last step told it since the ball was last in the picture, and
    // the ball didn't move: it is not where it was seen. That is where it is looked for now,
    // and where it is expected while it is not detected
    const bool expectable = hasTracked && predictable && frameWidth > 0;
    if (expectable) advance(current.x, current.z, dt, frameWidth);

    bool matched = false;
    const ml::Ball* ball = frameWidth > 0 ? pick(balls, frameWidth, matched) : nullptr;

    current = Step();
    if (ball) {
        // one steady ball; once followed it stays confirmed
        seenInARow = engaged ? CONFIRM_FRAMES : (matched ? seenInARow + 1 : 1);
        tracked = *ball;
        hasTracked = true;
        predictable = true;
        unseenSeconds = 0;
        const float offset = CameraGeometry::angle(ball->box(), frameWidth);
        leftSide = std::abs(offset) < LOST_SIDE_ANGLE ? 0.0f : (offset > 0 ? 1.0f : -1.0f);

        if (seenInARow >= CONFIRM_FRAMES) {
            current.phase = Phase::Following;
            current.visible = true;
            current.bearing = offset;
            current.distance = distanceOf(ball->radius, frameWidth);
            approach(current.bearing, current.distance, current.x, current.z);
        }
        return current;
    }

    unseenSeconds += dt;
    if (!engaged) {
        // a ball on its way to being confirmed survives a few missed frames, a detector that
        // flickers must not keep the robot standing
        if (seenInARow == 0 || unseenSeconds > CONFIRM_GAP_SECONDS) forget();
        return current;
    }

    // Not detected, and it was followed. Most likely it is still there: the robot goes on
    // toward where it must be by now, the less the longer it is not seen. Only when it is
    // known where that is (not after the remote controller drove, which moved the robot)
    const float hold = expectable ? HOLD_SECONDS : 0.0f;
    if (unseenSeconds < hold) {
        const float fade = 1 - unseenSeconds / hold;
        current.phase = Phase::Following;
        approach(CameraGeometry::angle(tracked.box(), frameWidth), distanceOf(tracked.radius, frameWidth), current.x, current.z);
        current.x *= fade;
        current.z *= fade;
        return current;
    }
    if (unseenSeconds < hold + LOST_TURN_SECONDS) {
        // the ball left on this side, it is probably just outside the picture
        current.phase = Phase::Lost;
        current.z = leftSide * LOST_TURN_SPEED;
        return current;
    }
    forget();
    return current;
}

void BallPlanner::pause() {
    counted = false;
    // the robot is moved by something else from now on, where the ball is can no longer be
    // worked out from what the planner commanded
    predictable = false;
}

void BallPlanner::reset() {
    current = Step();
    forget();
    counted = false;
    predictable = false;
}

void BallPlanner::drawDebug(cv::Mat& image) const {
    if (image.empty()) return;
    // green: the ball is in the frame, amber: it is not (the circle is where it is expected)
    const cv::Scalar color = current.visible ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
    if (hasTracked) {
        cv::circle(image, tracked.center, std::max(1, static_cast<int>(tracked.radius)), color, 2);
    }
    std::ostringstream label;
    label << phaseName(current.phase);
    if (current.phase == Phase::Following && !current.visible) label << " (not detected, going on)";
    if (current.visible) label << std::fixed << std::setprecision(2) << "  " << current.distance << " m, " << current.bearing << " rad";
    cv::putText(image, label.str(), cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
}
