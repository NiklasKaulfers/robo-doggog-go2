#include "BallPlanner.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include "opencv2/imgproc.hpp"
#include "../tracking/CameraGeometry.h"

using namespace robo::sdk::follow;
using robo::sdk::tracking::CameraGeometry;
using robo::sdk::tracking::RobotPose;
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
// seen is that ball, when the estimate of where it is was dropped (see pause()) or is off
// (see pick())
static constexpr float SAME_BALL_GATE = 0.25f;
// ... and the ball was seen no longer ago than this (s) when the estimate is still there, and
// the estimate has turned down this many frames in a row. One is a glitch (a wrong size, a blob),
// the estimate with what it learned of the ball is worth more than one sighting. Two in a row
// near where the ball was are a ball that really went somewhere else: it was hit
static constexpr float PICTURE_REGAIN_SECONDS = 0.5f;
static constexpr int REJECTIONS_BEFORE_RESTART = 2;
// yaw speed (rad/s) while looking for a ball that left the picture
static constexpr float LOST_TURN_SPEED = 0.3f;
// a ball is only looked for to a side when it was this far (rad) off the middle of the
// picture when it was last seen. One in the middle was reached, covered or picked up, it
// didn't leave sideways, and turning away from it would be a guess
static constexpr float LOST_SIDE_ANGLE = 0.35f;
// a step longer than this (a stalled camera) only counts as this much
static constexpr float MAX_STEP_SECONDS = 0.5f;
// a place this close (m) to the robot is not turned toward: the direction of it changes
// wildly with the slightest error, the robot would twitch
static constexpr float NEAR_AIM = 0.2f;
// the debug picture shows where the ball is expected to go in the next seconds
static constexpr float PATH_SECONDS = 2.0f;
static constexpr int PATH_STEPS = 10;

namespace {
// where the robot steers: direction (rad, positive = left) and distance (m)
struct Aim {
    float bearing = 0, distance = 0;
};
}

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

// which way a ball at this bearing left the picture: +1 left, -1 right, 0 not to a side
static float sideOf(float bearing) {
    return std::abs(bearing) < LOST_SIDE_ANGLE ? 0.0f : (bearing > 0 ? 1.0f : -1.0f);
}

static BallPredictor::Sighting sightingOf(const ml::Ball& ball, int frameWidth) {
    return BallPredictor::sighting(CameraGeometry::angle(ball.box(), frameWidth), BallPlanner::distanceOf(ball.radius, frameWidth),
                                   ball.radius, frameWidth);
}

// Where to steer for a ball that rolls: where it will be in a moment (later), but no farther
// from where it is now than MAX_LEAD_DISTANCE. A bad speed estimate must not send the robot
// far off
static Aim leadAim(const BallPredictor::Estimate& now, const BallPredictor::Estimate& later) {
    const cv::Vec2f from(now.distance * std::cos(now.bearing), now.distance * std::sin(now.bearing));
    const cv::Vec2f to(later.distance * std::cos(later.bearing), later.distance * std::sin(later.bearing));
    cv::Vec2f move = to - from;
    const float length = static_cast<float>(cv::norm(move));
    if (length > BallPlanner::MAX_LEAD_DISTANCE) move *= BallPlanner::MAX_LEAD_DISTANCE / length;
    const cv::Vec2f aim = from + move;
    return {std::atan2(aim[1], aim[0]), static_cast<float>(cv::norm(aim))};
}

// puts what is known of the ball into the step
static void describe(const BallPredictor::Estimate& ball, BallPlanner::Step& step) {
    step.bearing = ball.bearing;
    step.distance = ball.distance;
    step.ballSpeed = ball.speed;
    step.sigma = ball.sigma;
}

// the speeds toward the aim, for a ball that is where the estimate has it
static void steer(const BallPredictor::Estimate& ball, const Aim& aim, BallPlanner::Step& step) {
    describe(ball, step);
    step.aimBearing = aim.bearing;
    step.aimDistance = aim.distance;
    approach(aim.bearing, aim.distance, step.x, step.z);
    // a ball that is inside the stopping distance already is never walked up to, whatever
    // the aim says: a ball that rolls toward the robot, or that stopped, is not run into
    if (ball.distance <= BallPlanner::STOP_DISTANCE) step.x = 0;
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

const ml::Ball* BallPlanner::pick(const std::vector<ml::Ball>& balls, int frameWidth, Match& match) const {
    match = Match::None;
    const ml::Ball* best = nullptr;
    if (predictor.active()) {
        // the sighting nearest to where the estimate has the ball, in standard deviations
        // of what is expected (the estimate is unsure of itself while the ball is unseen,
        // so the ball may have moved farther) and inside what the ball can have rolled to
        float closest = std::numeric_limits<float>::infinity();
        for (const auto& ball : balls) {
            const auto sighting = sightingOf(ball, frameWidth);
            const float distance = predictor.gateDistance(sighting, pose);
            if (distance < closest && predictor.accepts(sighting, pose, unseenSeconds)) {
                closest = distance;
                best = &ball;
            }
        }
        if (best) match = Match::Estimate;
    }
    // Where the ball was in the picture. That is all there is when the estimate was dropped
    // (it was not known where the robot is). It is also the way to go on with a ball that
    // has just started to roll, or was hit: an estimate that is sure the ball rests turns it
    // down because it is not where it should be, though it is the same ball, seen a moment
    // later and some tens of centimeters away. But the estimate is not given up for one such
    // sighting: a wrong size, a half hidden ball also turn it down, and starting over from
    // them loses what the estimate knows (the speed of a ball that rolls) and jumps. The first
    // one counts as a frame in which the ball was not seen, the estimate goes on. Only when it
    // turns down the next one near the same place too, it starts again from it
    if (!best && hasTracked && (!predictor.active() || unseenSeconds <= PICTURE_REGAIN_SECONDS)) {
        float closest = SAME_BALL_GATE * frameWidth;
        for (const auto& ball : balls) {
            const float distance = static_cast<float>(cv::norm(ball.center - tracked.center));
            if (distance < closest) {
                closest = distance;
                best = &ball;
            }
        }
        if (best && predictor.active() && rejectedInARow + 1 < REJECTIONS_BEFORE_RESTART) {
            match = Match::Doubtful;
            return nullptr;
        }
        if (best) match = Match::Picture;
    }
    if (best) return best;
    // once a ball is being followed no other one takes over, a stray blob elsewhere in the
    // picture must not pull the robot away. The ball has to be lost first
    if (current.phase != Phase::Waiting) return nullptr;
    for (const auto& ball : balls) {
        if (!best || ball.radius > best->radius) best = &ball;
    }
    return best;
}

void BallPlanner::updatePose(const RobotPose* odometry, float dt) {
    // a pose that is not a number says nothing, the robot's commands do
    if (odometry && !(std::isfinite(odometry->x) && std::isfinite(odometry->y) && std::isfinite(odometry->yaw))) odometry = nullptr;
    const bool fromOdometry = odometry != nullptr;

    // The estimate of the ball is only good in the frame it was made in. It is a new frame
    // when the pose comes from somewhere else than at the step before, or is farther from
    // the one before than the robot can have moved (the odometry restarted)
    bool sameFrame = havePose && fromOdometry == egoFromOdometry;
    RobotPose next;
    if (fromOdometry) {
        next = *odometry;
        if (sameFrame && (std::hypot(next.x - pose.x, next.y - pose.y) > MAX_POSE_STEP ||
                          std::abs(CameraGeometry::wrapAngle(next.yaw - pose.yaw)) > MAX_POSE_YAW_STEP))
            sameFrame = false;
    } else if (sameFrame) {
        // no measurement: the robot did what it was told at the step before, driving along
        // a curve (the middle heading is a good enough one for the short time of a step)
        const float heading = pose.yaw + current.z * dt / 2;
        next = {pose.x + current.x * dt * std::cos(heading), pose.y + current.x * dt * std::sin(heading), pose.yaw + current.z * dt};
    }
    if (havePose && !sameFrame) {
        // From here it is only known where the ball was in the picture. That finds it again
        // when it is seen, but nothing is predicted before
        dropEstimate();
        predictable = false;
    }
    pose = next;
    havePose = true;
    egoFromOdometry = fromOdometry;
}

void BallPlanner::dropEstimate() {
    predictor.reset();
    rejectedInARow = 0;
}

void BallPlanner::forget() {
    hasTracked = false;
    seenInARow = 0;
    unseenSeconds = 0;
    wasMoving = false;
    sigmaAtSight = 0;
    dropEstimate();
}

const BallPlanner::Step& BallPlanner::step(const std::vector<ml::Ball>& balls, int frameWidth, Clock::time_point now,
                                           const RobotPose* odometry) {
    const Phase previous = current.phase;
    const bool engaged = previous != Phase::Waiting;
    const float dt = counted ? std::clamp(std::chrono::duration<float>(now - lastTime).count(), 0.0f, MAX_STEP_SECONDS) : 0.0f;
    lastTime = now;
    counted = true;

    // The robot moved since the last step, and the ball may have too (also while it is not
    // seen). Where the ball is expected is where the estimate has it by now, in relation
    // to where the robot is
    updatePose(odometry, dt);
    predictor.advance(dt);

    Match match = Match::None;
    const ml::Ball* ball = frameWidth > 0 ? pick(balls, frameWidth, match) : nullptr;

    current = Step();
    // a sighting that the estimate turned down once is not taken in, this frame has no ball
    if (match == Match::Doubtful) rejectedInARow++;
    if (ball) {
        // one steady ball; once followed it stays confirmed
        seenInARow = engaged ? CONFIRM_FRAMES : (match != Match::None ? seenInARow + 1 : 1);
        const auto sighting = sightingOf(*ball, frameWidth);
        if (match == Match::Estimate) {
            predictor.correct(sighting, pose);
            rejectedInARow = 0;
        } else {
            dropEstimate();
            predictor.start(sighting, pose);
        }
        tracked = *ball;
        hasTracked = true;
        predictable = predictor.active();
        unseenSeconds = 0;
        const auto estimate = predictor.now(pose);
        wasMoving = estimate.moving;
        sigmaAtSight = estimate.sigma;
        leftSide = sideOf(sighting.bearing);

        if (seenInARow >= CONFIRM_FRAMES) {
            // A ball that rests is walked up to. One that rolls is met where it will be by
            // the time the robot gets there, about as long as it takes to close the distance
            // to the stopping distance at INTERCEPT_SPEED
            Aim aim {estimate.bearing, estimate.distance};
            if (estimate.moving) {
                const float lead = std::clamp((estimate.distance - STOP_DISTANCE) / INTERCEPT_SPEED, 0.0f, MAX_LEAD_SECONDS);
                if (lead > 0) aim = leadAim(estimate, predictor.ahead(lead, pose));
            }
            current.phase = Phase::Following;
            current.visible = true;
            steer(estimate, aim, current);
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

    // Not detected, and it was followed. A ball that rested is most likely still there, one
    // that rolled is where its path says: the robot goes where it must be by now, the less
    // the longer it is not seen, so the camera sees it again. Only when it is known where
    // that is (not after the remote controller drove, which moved the robot)
    const bool known = predictor.active();
    const BallPredictor::Estimate estimate = predictor.now(pose);
    const float limit = known && predictable && frameWidth > 0 ? (wasMoving ? MAX_CHASE_SECONDS : HOLD_SECONDS) : 0.0f;
    if (unseenSeconds < limit) {
        // as likely as the time is short, and the position is as sure as it was
        const float confidence = std::clamp(std::min(1 - unseenSeconds / limit, 1 - (estimate.sigma - sigmaAtSight) / SIGMA_GROWTH_LIMIT), 0.0f, 1.0f);
        if (confidence > 0) {
            // right at the robot the direction means nothing, the robot would twitch
            Aim aim {estimate.distance < NEAR_AIM ? 0.0f : estimate.bearing, estimate.distance};
            current.phase = Phase::Following;
            steer(estimate, aim, current);
            current.x *= confidence;
            // a ball that rolls may roll on out of the picture, the robot still has to be
            // able to turn after it when it no longer walks
            current.z *= wasMoving ? std::max(confidence, TURN_FLOOR) : confidence;
            return current;
        }
    }
    if (unseenSeconds < limit + LOST_TURN_SECONDS) {
        // the ball left on this side, it is probably just outside the picture. For one that
        // rolled, the side is the one the chase ended on: where the path says it went, not
        // where it was last seen (the robot may have turned toward it by now). Not after
        // pause(), then nothing is predicted
        if (previous == Phase::Following && wasMoving && known) leftSide = sideOf(estimate.bearing);
        current.phase = Phase::Lost;
        current.z = leftSide * LOST_TURN_SPEED;
        // the estimate goes on while the ball is looked for, where it is expected is still of interest
        if (known) describe(estimate, current);
        return current;
    }
    forget();
    return current;
}

void BallPlanner::pause() {
    counted = false;
    // the robot is moved by something else from now on, where the ball is can no longer be
    // worked out from what the planner commanded, and a ball that rolled on meanwhile is
    // anywhere. The next pose starts a new frame
    predictable = false;
    havePose = false;
    dropEstimate();
}

void BallPlanner::reset() {
    current = Step();
    forget();
    counted = false;
    predictable = false;
    havePose = false;
}

// where in a picture this wide a ball at this bearing (rad, positive = left) is
static float columnOf(float bearing, int width) {
    return (0.5f - bearing / CameraGeometry::FOV) * static_cast<float>(width);
}

// the radius (pixels) a ball has at this distance in a picture this wide
static float pixelRadiusOf(float distance, int width) {
    return std::clamp(BallPlanner::BALL_DIAMETER / std::max(distance, 0.05f) * static_cast<float>(width) / (2 * CameraGeometry::FOV),
                      2.0f, static_cast<float>(width) / 2);
}

void BallPlanner::drawDebug(cv::Mat& image) const {
    if (image.empty()) return;
    // green: the ball is in the frame, amber: it is not (the circle is where it is expected)
    const cv::Scalar color = current.visible ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
    const bool followed = current.phase != Phase::Waiting && predictor.active();
    const bool predicted = followed && !current.visible;
    const int width = image.cols;
    // the picture has no height of the ball in it, the row it was last seen in is the best
    const float row = hasTracked ? std::clamp(tracked.center.y, 0.0f, static_cast<float>(image.rows - 1)) : image.rows * 0.6f;

    if (hasTracked && !predicted) {
        cv::circle(image, tracked.center, std::max(1, static_cast<int>(tracked.radius)), color, 2);
    }
    if (followed) {
        // where the ball is going (fainter the farther away in time), as the circles it
        // would be drawn as, when it is in the picture
        const auto path = predictor.path(PATH_SECONDS, PATH_STEPS);
        for (size_t i = 0; i < path.size(); i++) {
            const float dx = path[i].x - pose.x, dy = path[i].y - pose.y;
            const float bearing = CameraGeometry::wrapAngle(std::atan2(dy, dx) - pose.yaw);
            if (std::abs(bearing) > CameraGeometry::FOV / 2) continue;
            const double fade = 1.0 - 0.8 * static_cast<double>(i) / PATH_STEPS;
            cv::circle(image, cv::Point2f(columnOf(bearing, width), row), static_cast<int>(pixelRadiusOf(std::hypot(dx, dy), width)), color * fade, 1);
        }

        const auto estimate = predictor.now(pose);
        if (std::abs(estimate.bearing) <= CameraGeometry::FOV / 2) {
            const float column = columnOf(estimate.bearing, width);
            const float radius = pixelRadiusOf(estimate.distance, width);
            // not seen: the ball is thought to be here
            if (predicted) cv::circle(image, cv::Point2f(column, row), static_cast<int>(radius), color, 2);
            // how far off that may be: one standard deviation, as a ring
            const float ring = std::atan(estimate.sigma / std::max(estimate.distance, 0.05f)) / CameraGeometry::FOV * static_cast<float>(width);
            cv::circle(image, cv::Point2f(column, row), static_cast<int>(std::max(ring, radius + 3)), color, 1);
        } else {
            // outside the picture: an arrow at the edge it is beyond
            const bool left = estimate.bearing > 0;
            const cv::Point from(left ? 60 : width - 60, static_cast<int>(row));
            const cv::Point to(left ? 4 : width - 5, static_cast<int>(row));
            cv::arrowedLine(image, from, to, color, 3, cv::LINE_AA, 0, 0.4);
        }
    }

    std::ostringstream label;
    label << phaseName(current.phase);
    if (predicted) label << " (predicted, not seen)";
    else if (current.phase == Phase::Following && !current.visible) label << " (not detected, going on)";
    label << std::fixed << std::setprecision(2);
    if (followed) label << "  " << current.distance << " m, " << current.bearing << " rad";
    cv::putText(image, label.str(), cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    if (followed) {
        std::ostringstream detail;
        detail << std::fixed << std::setprecision(2) << "aim " << current.aimDistance << " m, " << current.aimBearing << " rad  v "
               << current.ballSpeed << " m/s  sigma " << current.sigma << " m";
        cv::putText(image, detail.str(), cv::Point(10, 52), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    }
}
