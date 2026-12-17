#ifndef FOLLOW_BALLPREDICTOR_H
#define FOLLOW_BALLPREDICTOR_H

#include <vector>
#include "opencv2/core.hpp"
#include "../tracking/TargetTracker.h"

namespace robo::sdk::follow {

// Estimates where a rolling tennis ball is, how fast it moves, and where it will be, from
// the sightings of the camera. It also predicts the ball while it is not seen, so the robot
// can lead a moving ball and drive to where the path says it is to get it back into view.
// Needs no robot (sightings, poses and time are passed in), so it can be tested with a
// simulated one. Not thread safe, call from one thread.
//
// The frame: everything is kept in the robot's odometry frame (x forward, y left, yaw
// counter-clockwise, the same as tracking::RobotPose at the moment the odometry started).
// The ball is estimated there, and not relative to the robot, because the robot moves and
// turns all the time: in the robot's frame a resting ball would seem to move, and the
// predictor would have to be told every step what the robot did. In a fixed frame a
// resting ball is still, and the robot's own motion only shows in the pose that is passed
// in with each sighting. now() and ahead() turn the estimate back into bearing and distance
// relative to the robot, which is what the planner works with.
//
// Only the ground plane is used: a ball in the air (bouncing, thrown) is tracked by where it
// is over the ground, it is the distance to it along the ground that the camera gives
// anyway. Distances are to the robot's origin, the offset of the camera is ignored.
//
// How it is used, once per camera frame:
//   advance(dt)                 time passes (also while the ball is not seen)
//   accepts(...) / gateDistance if the ball is seen: is this sighting the ball that is followed?
//   correct(...)                fuse the sighting that was matched
//   now(...) / ahead(...)       where is it, relative to the robot, now or in a moment
// start() takes the first sighting of a ball, reset() forgets it again (the caller does
// that on a break in the frames, a new ball, or when the ball is given up).
//
// Inside: a Kalman filter on position and velocity. A ball that is not seen slows down like
// a rolling one (its speed decays exponentially, see FRICTION_SECONDS), its path may bend
// (white acceleration noise). A sighting is a bearing, which is accurate, and a distance from
// the size of the ball, which is not: the noise of the distance is therefore larger than the
// noise sideways, and rotated into the world frame along the line of sight. Where the
// distance comes from the size, 1 / size, the sighting is made less long (sighting()) and the
// noise of it is worked out for where the ball is thought to be (correct()), so that neither
// a too short nor a too long distance pulls the estimate.
class BallPredictor {

public:

    // fixed frame, x forward, y left, yaw counter-clockwise
    using Pose = tracking::RobotPose;

    // one sighting of the ball, in the picture of a robot at some pose: direction (rad,
    // positive = left) and distance (m), and how far each of them may be off (standard
    // deviations, rad and m). rangeGrowth is how much the share the distance is off by grows
    // with the distance (per m), so that the noise can be worked out again for another
    // distance than the one the picture gave (see correct()); 0 if not known. Make it with
    // sighting()
    struct Sighting {
        float bearing = 0, distance = 0, bearingSigma = 0, rangeSigma = 0, rangeGrowth = 0;
    };

    // the ball relative to the robot
    struct Estimate {
        // direction (rad, positive = left) and distance (m)
        float bearing = 0, distance = 0;
        // m/s, 0 unless the ball is moving
        float speed = 0;
        // how far the position may be off (m, one standard deviation, grows while unseen)
        float sigma = 0;
        // the ball rolls: it is faster than MOVING_SPEED and the filter is sure of it, noise
        // in the distance does not make a resting ball move
        bool moving = false;
    };

    // How a ball slows down while it is not seen: its speed fades with this time constant (s),
    // after FRICTION_GRACE_SECONDS (a few missed frames). A ball that is seen is not slowed down
    // by the model: its speed is what the sightings say. A model that pulls it toward rest
    // between two sightings makes the estimate of a ball that rolls on evenly lag behind it,
    // the more the less the sightings tell (the distance). A ball rolls about FRICTION_SECONDS
    // times its speed before it stops (0.8 s: 1 m/s, 0.8 m, about 2 s)
    static constexpr float FRICTION_SECONDS = 0.8f;
    static constexpr float FRICTION_GRACE_SECONDS = 0.1f;
    // Process noise: how much the velocity wanders (acceleration noise, m^2/s^3), for a resting
    // ball and more for each m/s a ball moves. The speed is not used (0): the distance of a
    // ball that rolls away along the line of sight is noisy, and the more the velocity may
    // change, the less the filter can be sure of that speed (see MOVING_CHI2). Across the line
    // of sight the sightings are good enough to follow a change anyway
    static constexpr float Q_STILL = 0.015f;
    static constexpr float Q_PER_SPEED = 0.0f;
    // a ball seen the first time may move this fast (m/s, standard deviation)
    static constexpr float START_SPEED_SIGMA = 0.3f;
    // ... and one that is known to have moved (the estimate turned down where it was seen: it
    // was hit, or it came into the picture already rolling fast; BallPlanner starts it again
    // from the last two pictures): it may roll at up to MAX_BALL_SPEED, the velocity is learned
    // from the second picture (see start())
    static constexpr float MOVED_SPEED_SIGMA = 1.0f;
    // the bearing is good to this (rad)
    static constexpr float BEARING_SIGMA = 0.02f;
    // the distance is off by this fraction of itself, plus what the size in pixels is off by
    // (RADIUS_PX_FRACTION of the frame width, a ball does not have sharp edges)
    static constexpr float RANGE_REL = 0.06f;
    static constexpr float RADIUS_PX_FRACTION = 0.0012f;
    // the distance is never trusted closer than this (m)
    static constexpr float MIN_RANGE_SIGMA = 0.03f;
    // The distance comes from the size of the ball, 1 / size, and a noisy size makes it too long
    // on average by (size error / size)^2. sighting() takes this off again
    static constexpr float RANGE_DEBIAS = 1.0f;
    // the pose of the robot (odometry) is off by this much (m)
    static constexpr float POSE_SIGMA = 0.03f;
    // a ball does not roll faster than this (m/s), the speed estimate is clamped to it. A kicked
    // ball can be faster than 2 m/s (it was 2; balltest S12 tries up to 4). BallPlanner also uses
    // it for how far apart two pictures may be to start the estimate again from both. Only the
    // estimate of the ball is clamped: what the robot does is bounded by the planner's own
    // limits (MAX_FORWARD_SPEED, MAX_YAW_SPEED, MAX_LEAD_DISTANCE), not by this
    static constexpr float MAX_BALL_SPEED = 4.0f;
    // a ball is moving when it is faster than this (m/s) and a speed that large is not just
    // noise (the squared distance of the velocity from 0 in standard deviations is at least
    // MOVING_CHI2, 99 percent for two degrees of freedom)
    static constexpr float MOVING_SPEED = 0.2f;
    static constexpr float MOVING_CHI2 = 9.2f;
    // a sighting is the ball when its squared distance from the estimate, in standard
    // deviations of what is expected (the estimate grows less certain while unseen, so the
    // gate widens) is under GATE_CHI2 (three standard deviations for two degrees of freedom),
    // and it is also inside an ellipse around the estimate. That cap keeps a stray blob from
    // being taken for the ball once the filter has become unsure. Across the line of sight
    // (the bearing is good) the ellipse reaches GATE_BASE (m) plus GATE_PER_SPEED times the
    // distance the ball has rolled while unseen. Along it, it reaches GATE_RANGE_SIGMAS times
    // the noise of the distance farther, so a ball that is really there is not turned down
    // because its distance is noisy, which would make the estimate lag and lose it
    static constexpr float GATE_CHI2 = 11.8f;
    static constexpr float GATE_BASE = 0.5f;
    static constexpr float GATE_PER_SPEED = 0.5f;
    static constexpr float GATE_RANGE_SIGMAS = 2.0f;
    // a sighting farther than this (squared, in standard deviations) from the estimate is
    // suspect, it counts for less the farther it is
    static constexpr float OUTLIER_CHI2 = 4.0f;

    // a sighting of a ball with this bearing (rad, positive = left) and distance (m), of this
    // radius (pixels) in a frame this wide. How far it may be off follows from the size: a
    // ball that covers few pixels has a poor distance
    static Sighting sighting(float bearing, float distance, float radiusPx, int frameWidth);

    // forgets the ball
    void reset();
    // there is a ball
    bool active() const { return started; }

    // the first sighting of a ball, taken at robot. Its speed is not known: it is 0, give or
    // take speedSigma (m/s, START_SPEED_SIGMA for a ball that may well be resting,
    // MOVED_SPEED_SIGMA for one known to move, which then learns its speed from the next
    // sighting instead of taking seconds to)
    void start(const Sighting& sighting, const Pose& robot, float speedSigma = START_SPEED_SIGMA);
    // dt seconds pass, the estimate moves on and gets less certain. Call it every frame, the
    // ball is seen or not, before accepts() and correct()
    void advance(float dt);
    // squared distance of the sighting from the estimate in standard deviations of what is
    // expected, infinity if there is no ball or the input is not a number. For picking the
    // closest of several sightings
    float gateDistance(const Sighting& sighting, const Pose& robot) const;
    // is the sighting the ball that is followed? It has not been seen for unseenSeconds
    bool accepts(const Sighting& sighting, const Pose& robot, float unseenSeconds) const;
    // takes the sighting into the estimate, call it for one that accepts() says is the ball
    void correct(const Sighting& sighting, const Pose& robot);

    // the ball now, relative to robot (empty when not active, check active())
    Estimate now(const Pose& robot) const;
    // the ball in this many seconds, relative to robot. Only where the ball rolls by itself
    // is predicted, the noise is not added to the position, but sigma grows
    Estimate ahead(float seconds, const Pose& robot) const;
    // where the ball goes in the next seconds, in the odometry frame (x, y), steps + 1 points
    // from now to the end, for drawing. Empty when not active
    std::vector<cv::Point2f> path(float seconds, int steps) const;

private:

    // [x, y, vx, vy]: position (m) and velocity (m/s) in the odometry frame
    cv::Vec4f state = cv::Vec4f::zeros();
    // how uncertain that is
    cv::Matx44f covariance = cv::Matx44f::zeros();
    bool started = false;
    // seconds since the last sighting that was fused (the slowing starts after a while)
    float sinceSighting = 0;

    static bool usable(const Sighting& sighting, const Pose& robot);
    // where the sighting puts the ball in the odometry frame
    static cv::Vec2f worldOf(const Sighting& sighting, const Pose& robot);
    // how uncertain that is if the ball is at this distance (m) from the robot: wide along the
    // line of sight, narrow across it
    static cv::Matx22f noiseOf(const Sighting& sighting, const Pose& robot, float range);
    // how much of the dt seconds after unseenBefore seconds without a sighting the ball slows down
    static float slowingTime(float unseenBefore, float dt);
    // moves the state on by dt seconds without noise
    static cv::Vec4f rolled(const cv::Vec4f& state, float dt, float unseenBefore);
    // moves the state on and makes the covariance larger
    static void propagate(cv::Vec4f& state, cv::Matx44f& covariance, float dt, float unseenBefore);
    static Estimate estimateOf(const cv::Vec4f& state, const cv::Matx44f& covariance, const Pose& robot);
};
}

#endif //FOLLOW_BALLPREDICTOR_H
