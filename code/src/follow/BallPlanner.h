#ifndef FOLLOW_BALLPLANNER_H
#define FOLLOW_BALLPLANNER_H

#include <chrono>
#include <vector>
#include "opencv2/core.hpp"
#include "BallPredictor.h"
#include "../ml/BallDetector.h"
#include "../tracking/TargetTracker.h"

namespace robo::sdk::follow {

// Decides how the robot follows a tennis ball: turn toward it and walk up to it
// (STOP_DISTANCE, 0: right up to it, no waiting in front of it). Used when there are no photos of a person to follow. Needs no robot
// (detections, the robot's pose and time are passed in), so it can be tested with a simulated
// one. Not thread safe, call from one thread.
//
// Phases:  Waiting -> Following -> Lost -> Waiting
//  - Waiting: no ball, or one that was not seen steadily yet (CONFIRM_FRAMES sightings, a few
//    missed frames in between are fine). Stands still
//  - Following: turns toward the ball, walks forward when it is roughly ahead, more
//    slowly the closer it gets (and not at all at the stopping distance, if that is set). Never walks backward. A ball that rolls is not steered to where
//    it is but to where it will be in a moment (up to MAX_LEAD_SECONDS ahead, a BallPredictor
//    works out where from the last sightings), so the robot meets it instead of running behind
//    it. A ball that is not detected (blur, a glare, it left the picture, it rolled behind
//    something) does not end it: the robot goes where the ball should be by now, so the
//    camera sees it again (Step::visible is false then). A ball that rested keeps this up for
//    HOLD_SECONDS, one that rolled for up to MAX_CHASE_SECONDS, the speed fading out as it gets
//    less likely that the ball is there
//  - Lost: the ball was not seen again. If it left through the side of the picture, or where
//    it should be by now is off to a side, turns toward that side for a moment (it may have
//    rolled off), else (it vanished near the middle: it was reached, covered or picked up)
//    stands still. Then waits for a ball again. The ball is taken up again at once, without
//    a new confirmation, when it shows up where it is expected during all of this
// The speeds are only a request: they go through the robot's obstacle avoidance, and the
// remote controller overrides them.
//
// Where the robot is: the ball is followed in the frame of the robot's odometry, so the
// robot's own motion is not mistaken for the ball's. Pass the measured pose to step() when
// there is one: the speeds that were asked for are not what the robot did on stairs or
// when obstacle avoidance slows it down, and it matters most while the ball is not seen. Without
// one the commands are integrated into a pose (a test with a simulated robot that does as it is told).
class BallPlanner {

public:

    using Clock = std::chrono::steady_clock;

    enum class Phase { Waiting, Following, Lost };

    struct Step {
        // forward speed (m/s) and yaw speed (rad/s, positive = left)
        float x = 0, z = 0;
        Phase phase = Phase::Waiting;
        // the ball followed is in this frame (false while Following on, see above: the robot
        // is going where the ball should be)
        bool visible = false;
        // where the ball is relative to the robot, as the estimate has it: direction (rad,
        // positive = left) and distance (m). Set while a ball is followed (Following and
        // Lost), also while it is not seen, then it is where it is expected
        float bearing = 0, distance = 0;
        // where the robot steers (same units): the same as above for a ball that rests, ahead
        // of it for one that rolls
        float aimBearing = 0, aimDistance = 0;
        // how fast the ball rolls (m/s), 0 unless it does, and how far its position may be
        // off (m, one standard deviation)
        float ballSpeed = 0, sigma = 0;
    };

    // a ball needs to be seen in this many frames before the robot moves for it, one stray
    // yellow blob is not a ball
    static constexpr int CONFIRM_FRAMES = 3;
    // ... without being missed for longer than this in between (a detector that flickers
    // must not keep the robot standing)
    static constexpr float CONFIRM_GAP_SECONDS = 0.5f;
    // tennis balls are 6.7 cm across
    static constexpr float BALL_DIAMETER = 0.067f;
    // the robot stops this far from the ball: 0, it walks right up to it (and may nudge it).
    // Its speed tapers off with the distance, and the ball is not waited in front of: once
    // it is reached it disappears from the picture and the unseen chase ends it
    static constexpr float STOP_DISTANCE = 0.0f;
    static constexpr float MAX_FORWARD_SPEED = 0.4f;
    static constexpr float MAX_YAW_SPEED = 0.6f;
    // how long a ball that rested and is not detected is assumed to still be there: the robot
    // goes on toward where it must be, its speed fading out over this time
    static constexpr float HOLD_SECONDS = 1.0f;
    // the same for a ball that was rolling: it may be anywhere along its path, and the robot
    // goes there for this long at most (it walks 0.6 m in that time at the very most)
    static constexpr float MAX_CHASE_SECONDS = 3.0f;
    // the chase is also over when the position of the ball has become this much (m) more
    // uncertain than it was when it was last seen: it can be anywhere then
    static constexpr float SIGMA_GROWTH_LIMIT = 0.8f;
    // while chasing a ball that rolled the robot keeps at least this share of its turning
    // speed, so it can follow a ball that rolls on while the walking has faded out
    static constexpr float TURN_FLOOR = 0.5f;
    // a ball that rolls is met where it will be in (distance - STOP_DISTANCE) / INTERCEPT_SPEED
    // seconds, the speed (m/s) the robot is thought to close the distance with. It looks no
    // farther ahead than MAX_LEAD_SECONDS, and the aim is no farther from the ball than
    // MAX_LEAD_DISTANCE (m): a bad speed estimate must not send the robot far off
    static constexpr float INTERCEPT_SPEED = 0.3f;
    static constexpr float MAX_LEAD_SECONDS = 1.0f;
    static constexpr float MAX_LEAD_DISTANCE = 0.8f;
    // a pose that is farther from the one of the step before is not taken for a measurement of
    // the robot's own motion (m, rad): the frame has changed (the odometry restarted or was
    // reset, a camera frame came very late), the estimate of the ball is dropped
    static constexpr float MAX_POSE_STEP = 0.35f;
    static constexpr float MAX_POSE_YAW_STEP = 0.7f;
    // after the chase: how long it turns toward the side the ball went, then it stands still
    static constexpr float LOST_TURN_SECONDS = 1.5f;

    // one camera frame: the balls found in it (any order), the frame width in pixels, and the
    // pose of the robot at that moment in the frame of its odometry (null: not known, see above)
    const Step& step(const std::vector<ml::Ball>& balls, int frameWidth, Clock::time_point now,
                     const tracking::RobotPose* odometry = nullptr);

    // the robot was not driven by the planner since the last step (remote controller,
    // sensor trouble): the time until the next step doesn't count, and where the ball
    // is can no longer be told, nothing is predicted until it is seen again
    void pause();
    // operator reset: forget the ball
    void reset();

    Phase phase() const { return current.phase; }
    static const char* phaseName(Phase phase);
    // distance (m) of a ball of this radius (pixels) in a frame of this width
    static float distanceOf(float radius, int frameWidth);
    // draws the ball followed, where it is expected to go, and the phase into image (the
    // frame) for debugging
    void drawDebug(cv::Mat& image) const;

private:

    Step current;
    // estimates where the ball is and how it moves, in the frame of the odometry
    BallPredictor predictor;
    // where the robot is in that frame (as of the last step), and where it came from: the
    // measured odometry or the commands integrated (see step())
    tracking::RobotPose pose;
    bool havePose = false;
    bool egoFromOdometry = false;
    // the ball followed as last seen in the picture. The estimate of the predictor is what
    // is followed; this is for drawing, and for finding the ball again by where it was in
    // the picture when the predictor was reset (see pause())
    ml::Ball tracked;
    bool hasTracked = false;
    // false when it is not known where the ball is in relation to the robot (the robot was
    // not driven by the planner since the ball was seen: pause(), or the odometry broke off)
    bool predictable = false;
    // the ball rolled when it was last seen, and how uncertain its position was then
    bool wasMoving = false;
    float sigmaAtSight = 0;
    // frames in a row, since the ball was last taken into the estimate, in which a ball near
    // where it was in the picture was turned down by the estimate (see pick())
    int rejectedInARow = 0;
    // the ball as it was last seen in a picture, whether the estimate took it in or turned it
    // down: the sighting, the pose it was seen from, and how long ago that was (s). When the estimate has to start again from a sighting (see pick()), it
    // starts from these two pictures, with the speed they show: a ball that came into the
    // picture fast, or was hit, is not taken for one that rests (and lost again in the next
    // frame, because it is not where a resting ball would be)
    bool hasLastSeen = false;
    BallPredictor::Sighting lastSighting;
    tracking::RobotPose lastSightingPose;
    float sinceLastSeen = 0;
    // the estimate took the last picture in, or it can be the same ball as the one before it,
    // moved (see howMoved() in BallPlanner.cpp): only then is it a place pick() looks for the
    // ball near
    bool lastSeenTaken = false;
    bool lastSeenMoved = false;
    // the estimate was started again from two pictures and has not yet taken in a sighting that
    // goes on the way the two said: it is not taken for a ball that rolls (no lead, a chase of
    // HOLD_SECONDS) until then. A sighting that does not go on that way starts it again at rest
    // (the two were a blob and the ball). A ball that is not followed yet is not followed while
    // its estimate is such a restart. The first of the two pictures, the pose it was seen from,
    // and the time between the two; the second, its pose, and the time since it
    bool unconfirmedRestart = false;
    BallPredictor::Sighting restartSighting;
    tracking::RobotPose restartPose;
    float restartSeconds = 0;
    BallPredictor::Sighting restartSecond;
    tracking::RobotPose restartSecondPose;
    float sinceRestartSecond = 0;
    // sightings of a ball that is not confirmed yet
    int seenInARow = 0;
    // which way the ball left the picture: +1 left, -1 right, 0 it didn't (or isn't known)
    float leftSide = 0;
    // time since the ball was last seen
    float unseenSeconds = 0;
    bool counted = false;
    Clock::time_point lastTime;

    // how pick() found the ball: none (no ball in the frame, or not the one followed), where
    // the estimate has it, only where it was in the picture a moment ago (last taken in, or
    // turned down a frame ago; the estimate is dropped, or the ball moved in a way it did not
    // expect twice in a row, or once while the ball is not confirmed yet: see pick()), or
    // doubtful (the estimate turns it down once while a ball is followed, the frame counts as
    // one without the ball). A Picture match with an estimate starts it again from the last
    // two pictures (see hasLastSeen) when they can be the same ball that moved (howMoved() in
    // BallPlanner.cpp: no faster than MAX_BALL_SPEED, about the same size); when they cannot, a
    // ball that is not followed yet counts the frame as one without it
    enum class Match { None, Estimate, Picture, Doubtful };

    // the ball to follow in this frame, null if none; match: it is the one seen last
    const ml::Ball* pick(const std::vector<ml::Ball>& balls, int frameWidth, Match& match) const;
    // sets pose from the odometry, or from what the robot was told to do since the last step.
    // When the frame is not the one of the step before, the predictor is dropped
    void updatePose(const tracking::RobotPose* odometry, float dt);
    // drops the estimate of where the ball is (the pictures it was made from stay as they were)
    void dropEstimate();
    // the ball now, relative to the robot, as the estimate has it (not moving while
    // unconfirmedRestart)
    BallPredictor::Estimate estimateNow() const;
    // keeps this sighting of the ball in mind as the last one (see hasLastSeen)
    // (taken: the estimate took it in)
    void remember(const BallPredictor::Sighting& sighting, bool taken);
    // forgets the ball
    void forget();
};
}

#endif //FOLLOW_BALLPLANNER_H
