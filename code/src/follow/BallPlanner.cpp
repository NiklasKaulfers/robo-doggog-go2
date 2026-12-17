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

// rad/s of turning per rad of bearing, and m/s of walking per m of distance (the walk tapers off as the ball is reached)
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
// The picture match reaches farther than SAME_BALL_GATE for a ball close by: as far as it can
// roll at PICTURE_MATCH_SPEED since it was last seen, but over no more than this time (s), one
// picture at 10 a second. That is 0.2 m: farther than SAME_BALL_GATE only for a ball closer
// than about 0.35 m. One that was not seen for longer can be anywhere, a blob off to a side is
// not taken for it. It was 0.2 s (and 4 m/s): at 5 pictures a second a blob 0.55 to 0.6 rad
// beside a ball 0.45 m away was taken for it, and the robot ran to within 0.03 m of the ball
// (balltest S15)
static constexpr float PICTURE_REACH_SECONDS = 0.1f;
// How fast (m/s) a ball is taken to roll for the picture match: how far it reaches (above), and
// whether a sighting the estimate turned down is a place to look for the ball near (remember()).
// Lower than MAX_BALL_SPEED: with 4 m/s over 0.2 s a blob 0.6 rad to the side of a ball 0.7 m
// away, or two blobs one after the other, each 0.4 rad from the one before (at 5 pictures a
// second), were taken for the ball (balltest S15). Balls faster than this are not found
// again by the picture match when the estimate loses them (see Known limits in
// docs/ball-prediction.md)
static constexpr float PICTURE_MATCH_SPEED = 2.0f;
// Two pictures are taken for the same ball that moved (and the estimate is started again from
// both, with the speed they show) only when it got no farther than a ball rolls (MAX_BALL_SPEED)
// in the time between, and its size changed by no more than this factor (plus what rolling
// that far explains), see howMoved(). A stray blob or a second ball beside a resting ball, or a
// wrong size, would otherwise become a ball that rolls fast, and the robot would lead it. 1.8:
// the sizes are noisy (a ball 1.2 m away was seen as 1.0 to 1.4 m in the simulation), a wrong
// size is about twice the distance
static constexpr float SAME_BALL_SIZE_RATIO = 1.8f;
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
    // never backward, and not at all when the ball is not roughly ahead. The speed tapers
    // off with the distance, so the robot slows down as it reaches the ball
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

namespace {
// how a sighting can be the same ball as one before it: it can (Same), only its size cannot (a
// wrong size, or another ball in the same direction), or it is somewhere else in the picture
// than the ball can have got to (Place: a blob beside it, or another ball)
enum class Moved { Same, Size, Place };
}

// How can sighting b, seconds after sighting a, be the same ball? Across the line of sight the
// bearings tell how far it moved (at the nearer of the two distances, less what the noise of
// the bearing can make), along it the distances do (less what their noise can make), and the
// size may not have changed by more than SAME_BALL_SIZE_RATIO plus what rolling explains. All
// of it no farther than a ball rolls (at speed, MAX_BALL_SPEED unless told) in the time
static Moved howMoved(const BallPredictor::Sighting& a, const RobotPose& poseA, const BallPredictor::Sighting& b, const RobotPose& poseB,
                      float seconds, float speed = BallPredictor::MAX_BALL_SPEED) {
    if (!(seconds > 0) || !(a.distance > 0) || !(b.distance > 0)) return Moved::Place;
    const float reach = speed * seconds;
    const float nearer = std::min(a.distance, b.distance), farther = std::max(a.distance, b.distance);
    const float angleA = poseA.yaw + a.bearing, angleB = poseB.yaw + b.bearing;
    const float dx = poseB.x + nearer * std::cos(angleB) - (poseA.x + nearer * std::cos(angleA));
    const float dy = poseB.y + nearer * std::sin(angleB) - (poseA.y + nearer * std::sin(angleA));
    const float across = std::max(std::hypot(dx, dy) - 2 * nearer * std::hypot(a.bearingSigma, b.bearingSigma), 0.0f);
    if (!(across <= reach)) return Moved::Place;
    const float along = std::max(farther - nearer - 2 * std::hypot(a.rangeSigma, b.rangeSigma), 0.0f);
    if (!(farther <= SAME_BALL_SIZE_RATIO * nearer + reach) || !(std::hypot(across, along) <= reach)) return Moved::Size;
    return Moved::Same;
}

// Where to steer for a ball that rolls: where it will be in a moment (later), but no farther
// from where it is now than MAX_LEAD_DISTANCE: a bad speed estimate must not send the robot far
// off. How far ahead is up to step(): distance / INTERCEPT_SPEED, at most MAX_LEAD_SECONDS, so
// only a ball closer than 0.3 m gets a shorter lead (with STOP_DISTANCE 0)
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
    // right at the robot the direction is not turned toward (the ball is at the nose, its
    // bearing jumps with the slightest error, and the distances are to the robot's origin, not
    // to the camera): the robot only walks on, slowly. But only when the ball is roughly ahead:
    // one off to a side or behind is not walked toward (approach() does not walk beyond
    // TURN_FIRST_ANGLE), the robot stands
    step.aimBearing = aim.bearing;
    step.aimDistance = aim.distance;
    approach(aim.bearing, aim.distance, step.x, step.z);
    if (aim.distance < NEAR_AIM) step.z = 0;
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
        // Near where it was last taken in, in the picture (SAME_BALL_GATE of the width). And
        // near where it was last seen (taken in, or turned down a frame ago if that can have been
        // the same ball, moved: a blob beside the ball must not be a step from which the next
        // blob is reached), in the direction from the robot with the robot's own turning taken
        // out: within SAME_BALL_GATE of the field of view, or as far as the ball can roll in the
        // time (PICTURE_MATCH_SPEED) at the distance it was last seen at (a ball hit or kicked right in front of the
        // robot). Not at the distance of the sighting looked at: a big blob close by would reach
        // across almost the whole picture
        const bool sinceSeen = hasLastSeen && (lastSeenTaken || lastSeenMoved) && sinceLastSeen > 0;
        float closest = 1;
        for (const auto& ball : balls) {
            float distance = static_cast<float>(cv::norm(ball.center - tracked.center)) / (SAME_BALL_GATE * frameWidth);
            if (sinceSeen) {
                const auto sighting = sightingOf(ball, frameWidth);
                const float turned = CameraGeometry::wrapAngle(pose.yaw + sighting.bearing - lastSightingPose.yaw - lastSighting.bearing);
                const float rolled = PICTURE_MATCH_SPEED * std::min(sinceLastSeen, PICTURE_REACH_SECONDS);
                const float reach = std::max(SAME_BALL_GATE * CameraGeometry::FOV, std::atan(rolled / std::max(lastSighting.distance, 0.05f)));
                distance = std::min(distance, std::abs(turned) / reach);
            }
            if (distance < closest) {
                closest = distance;
                best = &ball;
            }
        }
        // The first one is doubtful while a ball is followed: step() keeps it in mind but does
        // not follow it. A ball that is not followed yet has an estimate of a frame or two,
        // there is nothing to keep: it starts again from the two pictures at once (a ball that
        // comes into the picture fast must not need more frames to be confirmed)
        if (best && predictor.active() && current.phase != Phase::Waiting && rejectedInARow + 1 < REJECTIONS_BEFORE_RESTART) {
            match = Match::Doubtful;
            return best;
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
    // the pose it was seen from is in the frame of the estimate
    hasLastSeen = false;
    lastSeenTaken = false;
    lastSeenMoved = false;
    unconfirmedRestart = false;
}

void BallPlanner::remember(const BallPredictor::Sighting& sighting, bool taken) {
    lastSeenTaken = taken;
    // A place to look for the ball near (pick()) if it can be the same ball as the last one,
    // rolled at no more than PICTURE_MATCH_SPEED. A wrong size changes the distance, not where
    // the ball is in the picture: a sighting whose size does not fit is still such a place, if
    // it is in about the same direction (SAME_BALL_GATE of the field of view). One far to a side
    // whose size does not fit either is something else (a big blob close by)
    if (hasLastSeen) {
        const Moved how = howMoved(lastSighting, lastSightingPose, sighting, pose, sinceLastSeen, PICTURE_MATCH_SPEED);
        const float turned = CameraGeometry::wrapAngle(pose.yaw + sighting.bearing - lastSightingPose.yaw - lastSighting.bearing);
        lastSeenMoved = how == Moved::Same || (how == Moved::Size && std::abs(turned) <= SAME_BALL_GATE * CameraGeometry::FOV);
    } else {
        lastSeenMoved = false;
    }
    hasLastSeen = true;
    lastSighting = sighting;
    lastSightingPose = pose;
    sinceLastSeen = 0;
}

BallPredictor::Estimate BallPlanner::estimateNow() const {
    BallPredictor::Estimate estimate = predictor.now(pose);
    if (unconfirmedRestart) {
        estimate.moving = false;
        estimate.speed = 0;
    }
    return estimate;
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
    if (hasLastSeen) sinceLastSeen += dt;
    if (unconfirmedRestart) sinceRestartSecond += dt;

    Match match = Match::None;
    const ml::Ball* ball = frameWidth > 0 ? pick(balls, frameWidth, match) : nullptr;

    current = Step();
    // a sighting that the estimate turned down once is not taken in, this frame has no ball.
    // It is kept in mind, see below
    if (match == Match::Doubtful) {
        rejectedInARow++;
        remember(sightingOf(*ball, frameWidth), false);
        ball = nullptr;
    }
    // The estimate turned down the ball where it was a moment ago in the picture. If the last
    // picture and this one can be the same ball that moved, it moved in a way the estimate did
    // not expect (it came in fast, or was hit): see below. If not (a blob beside it, a wrong
    // size), a ball that is not followed yet is not started over from it: the frame counts as
    // one without the ball
    const bool picture = match == Match::Picture && predictor.active() && hasLastSeen;
    const bool moved = picture && ball && howMoved(lastSighting, lastSightingPose, sightingOf(*ball, frameWidth), pose, sinceLastSeen) == Moved::Same;
    if (picture && !moved && !engaged) ball = nullptr;
    // The estimate was started again from two pictures, and takes this one in, but it is not
    // where that ball can have got to. A wrong size: the frame counts as one without the ball.
    // The ball, after the two were a blob and the ball: it starts again from it, at rest. It is
    // compared with the second of the two pictures, not the last one seen: a sighting turned
    // down in between (Doubtful) is not one of them
    bool jumped = false;
    if (ball && match == Match::Estimate && unconfirmedRestart) {
        const auto sighting = sightingOf(*ball, frameWidth);
        const Moved how = howMoved(restartSecond, restartSecondPose, sighting, pose, sinceRestartSecond);
        if (how == Moved::Size) {
            ball = nullptr;
        } else if (how == Moved::Place) {
            jumped = true;
        } else {
            // The ball has to go on the way the two pictures said. A blob and then the ball again
            // are two pictures that say it moved, the third says it is back: that was no ball
            // that moved. The three are compared at the distance of this one (the bearings are
            // good, the distances are not): the speed from the last picture to this one is the
            // one of the two pictures, give or take half of it and the noise of the bearings
            const float at = sighting.distance;
            const auto place = [at](const BallPredictor::Sighting& s, const RobotPose& p) {
                const float angle = p.yaw + s.bearing;
                return cv::Vec2f(p.x + at * std::cos(angle), p.y + at * std::sin(angle));
            };
            const cv::Vec2f before = (place(restartSecond, restartSecondPose) - place(restartSighting, restartPose)) / restartSeconds;
            const cv::Vec2f since = (place(sighting, pose) - place(restartSecond, restartSecondPose)) / sinceRestartSecond;
            const float noise = std::sqrt(2.0f) * sighting.bearingSigma * at / sinceRestartSecond;
            jumped = !(cv::norm(since - before) <= 0.5 * cv::norm(before) + noise);
        }
    }
    if (ball) {
        // one steady ball; once followed it stays confirmed
        seenInARow = engaged ? CONFIRM_FRAMES : (match != Match::None ? seenInARow + 1 : 1);
        const auto sighting = sightingOf(*ball, frameWidth);
        if (jumped) {
            dropEstimate();
            predictor.start(sighting, pose);
        } else if (match == Match::Estimate) {
            // a ball started again from two pictures is a ball that moves once the estimate
            // takes the next one in where it expected it (see above)
            unconfirmedRestart = false;
            predictor.correct(sighting, pose);
            rejectedInARow = 0;
        } else if (moved) {
            // It starts again from the last picture and this one, with the speed they show, so
            // it does not take a fast ball for one that rests and lose it again in the next
            // frame. Until the next picture is where that speed says, it is not led and not
            // taken for one that rolls (two pictures may still be a blob and the ball)
            const auto before = lastSighting;
            const auto from = lastSightingPose;
            const float seconds = sinceLastSeen;
            dropEstimate();
            predictor.start(before, from, BallPredictor::MOVED_SPEED_SIGMA);
            predictor.advance(seconds);
            predictor.correct(sighting, pose);
            if (!predictor.active()) {
                predictor.start(sighting, pose);
            } else {
                unconfirmedRestart = true;
                restartSighting = before;
                restartPose = from;
                restartSeconds = seconds;
                restartSecond = sighting;
                restartSecondPose = pose;
                sinceRestartSecond = 0;
            }
        } else {
            dropEstimate();
            predictor.start(sighting, pose);
        }
        remember(sighting, true);
        tracked = *ball;
        hasTracked = true;
        predictable = predictor.active();
        unseenSeconds = 0;
        const auto estimate = estimateNow();
        wasMoving = estimate.moving;
        sigmaAtSight = estimate.sigma;
        leftSide = sideOf(sighting.bearing);

        // A ball that is not followed yet is not followed from a frame in which its estimate was
        // just started again from two pictures that are not confirmed (see above): the two may
        // be the ball and a blob beside it, and the estimate goes on with the speed they show.
        // It is followed once the next picture says they were the same ball, one picture later
        if (seenInARow >= CONFIRM_FRAMES && (engaged || !unconfirmedRestart)) {
            // A ball that rests is walked up to. One that rolls is met where it will be by
            // the time the robot gets there, about as long as it takes to close the distance
            // to the stopping distance (0: to the ball) at INTERCEPT_SPEED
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
    const BallPredictor::Estimate estimate = estimateNow();
    const float limit = known && predictable && frameWidth > 0 ? (wasMoving ? MAX_CHASE_SECONDS : HOLD_SECONDS) : 0.0f;
    if (unseenSeconds < limit) {
        // as likely as the time is short, and the position is as sure as it was
        const float confidence = std::clamp(std::min(1 - unseenSeconds / limit, 1 - (estimate.sigma - sigmaAtSight) / SIGMA_GROWTH_LIMIT), 0.0f, 1.0f);
        if (confidence > 0) {
            Aim aim {estimate.bearing, estimate.distance};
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
