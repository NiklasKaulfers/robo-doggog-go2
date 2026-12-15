#ifndef FOLLOW_BALLPLANNER_H
#define FOLLOW_BALLPLANNER_H

#include <chrono>
#include <vector>
#include "opencv2/core.hpp"
#include "../ml/BallDetector.h"

namespace robo::sdk::follow {

// Decides how the robot follows a tennis ball: turn toward it, walk up to it and stop a
// little before it. Used when there are no photos of a person to follow. Needs no robot
// (detections and time are passed in), so it can be tested with a simulated one. Not
// thread safe, call from one thread.
//
// Phases:  Waiting -> Following -> Lost -> Waiting
//  - Waiting: no ball, or one that was not seen steadily yet (CONFIRM_FRAMES sightings, a few
//    missed frames in between are fine). Stands still
//  - Following: turns toward the ball, walks forward when it is roughly ahead, stops at
//    the stopping distance. Never walks backward. A frame the detector misses the ball in
//    (blur, a low confidence, a glare) does not end it: for HOLD_SECONDS the ball is assumed
//    to still be there, where it was moved by what the robot did since, and the robot goes
//    on toward it, slower and slower (Step::visible is false then)
//  - Lost: the ball is gone for longer than that. If it left through the side of the picture,
//    turns toward that side for a moment (it may have rolled off), else (it vanished near
//    the middle: it was reached, covered or picked up) stands still. Then waits for a ball
//    again. The ball is taken up again at once, without a new confirmation, when it shows
//    up where it is expected during all of this
// The speeds are only a request: they go through the robot's obstacle avoidance, and the
// remote controller overrides them.
class BallPlanner {

public:

    using Clock = std::chrono::steady_clock;

    enum class Phase { Waiting, Following, Lost };

    struct Step {
        // forward speed (m/s) and yaw speed (rad/s, positive = left)
        float x = 0, z = 0;
        Phase phase = Phase::Waiting;
        // the ball followed is in this frame (false while Following on, see above)
        bool visible = false;
        // where it is relative to the robot: direction (rad, positive = left) and
        // estimated distance (m); only set while visible
        float bearing = 0, distance = 0;
    };

    // a ball needs to be seen in this many frames before the robot moves for it, one stray
    // yellow blob is not a ball
    static constexpr int CONFIRM_FRAMES = 3;
    // ... without being missed for longer than this in between (a detector that flickers
    // must not keep the robot standing)
    static constexpr float CONFIRM_GAP_SECONDS = 0.5f;
    // tennis balls are 6.7 cm across
    static constexpr float BALL_DIAMETER = 0.067f;
    // the robot stops this far from the ball, it is never pushed
    static constexpr float STOP_DISTANCE = 0.5f;
    static constexpr float MAX_FORWARD_SPEED = 0.4f;
    static constexpr float MAX_YAW_SPEED = 0.6f;
    // how long a ball that is not detected is assumed to still be there: the robot goes on
    // toward where it must be, its speed fading out over this time
    static constexpr float HOLD_SECONDS = 1.0f;
    // after that: how long it turns toward the side the ball left, then it stands still
    static constexpr float LOST_TURN_SECONDS = 1.5f;

    // one camera frame: the balls found in it (any order) and the frame width in pixels
    const Step& step(const std::vector<ml::Ball>& balls, int frameWidth, Clock::time_point now);

    // the robot was not driven by the planner since the last step (remote controller,
    // sensor trouble): the time until the next step doesn't count
    void pause();
    // operator reset: forget the ball
    void reset();

    Phase phase() const { return current.phase; }
    static const char* phaseName(Phase phase);
    // distance (m) of a ball of this radius (pixels) in a frame of this width
    static float distanceOf(float radius, int frameWidth);
    // draws the ball followed and the phase into image (the frame) for debugging
    void drawDebug(cv::Mat& image) const;

private:

    Step current;
    // the ball followed: as last seen, and while it is not seen where it should be by now
    // (moved on with what the robot did, see advance)
    ml::Ball tracked;
    bool hasTracked = false;
    // false when the robot was not driven by the planner since the ball was seen (pause()):
    // then it is not known where the ball is in relation to the robot
    bool predictable = false;
    // sightings of a ball that is not confirmed yet
    int seenInARow = 0;
    // which way the ball left the picture: +1 left, -1 right, 0 it didn't (or isn't known)
    float leftSide = 0;
    // time since the ball was last seen
    float unseenSeconds = 0;
    bool counted = false;
    Clock::time_point lastTime;

    // the ball to follow in this frame, null if none; matched: it is the one seen last
    const ml::Ball* pick(const std::vector<ml::Ball>& balls, int frameWidth, bool& matched) const;
    // the robot drove at speeds x, z for dt seconds and the ball stood still: moves tracked to
    // where it appears in the picture now. Turning shifts it sideways, walking makes it bigger
    void advance(float x, float z, float dt, int frameWidth);
    // forgets the ball
    void forget();
};
}

#endif //FOLLOW_BALLPLANNER_H
