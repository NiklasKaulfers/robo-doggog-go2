#include "BallPredictor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include "../tracking/CameraGeometry.h"

using namespace robo::sdk::follow;
using robo::sdk::tracking::CameraGeometry;

// a covariance with less spread than this (squared correlation share) is treated as broken
static constexpr float MIN_DETERMINANT_SHARE = 1e-6f;
// the noise of a sighting is worked out for a ball no closer than this (m)
static constexpr float MIN_NOISE_RANGE = 0.2f;

// m^-1 of a symmetric 2x2, false if it can't be inverted (never for a covariance that went
// through the updates here, but one wrong number must not become nan everywhere)
static bool invert(const cv::Matx22f& m, cv::Matx22f& inverse) {
    const float det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    if (!(m(0, 0) > 0 && m(1, 1) > 0 && det > MIN_DETERMINANT_SHARE * m(0, 0) * m(1, 1))) return false;
    inverse = cv::Matx22f(m(1, 1), -m(0, 1), -m(1, 0), m(0, 0)) * (1 / det);
    return true;
}

// v^T m v
static float quadratic(const cv::Matx22f& m, const cv::Vec2f& v) {
    return v[0] * (m(0, 0) * v[0] + m(0, 1) * v[1]) + v[1] * (m(1, 0) * v[0] + m(1, 1) * v[1]);
}

// the upper left (position) 2x2 block
static cv::Matx22f positionBlock(const cv::Matx44f& m) {
    return m.get_minor<2, 2>(0, 0);
}

// the noise of the distance (m) of a ball at this distance, as sighting() works it out
static float rangeNoise(float range, float growth) {
    return std::max(BallPredictor::MIN_RANGE_SIGMA, range * std::hypot(BallPredictor::RANGE_REL, growth * range));
}

BallPredictor::Sighting BallPredictor::sighting(float bearing, float distance, float radiusPx, int frameWidth) {
    // the size of the ball in pixels is off by about the same number of pixels whatever its
    // size, so a ball that is far (small) has a larger share of it than one that is near
    const float radius = std::max(radiusPx, 1.0f);
    const float pixelError = RADIUS_PX_FRACTION * static_cast<float>(std::max(frameWidth, 1));
    // distance = scale / radius, so the share (pixel error / radius) grows with the distance
    const float growth = distance > 0 ? pixelError / (radius * distance) : 0.0f;
    const float share = pixelError / radius;
    return {bearing, distance / (1 + RANGE_DEBIAS * share * share), BEARING_SIGMA, rangeNoise(distance, growth), growth};
}

bool BallPredictor::usable(const Sighting& sighting, const Pose& robot) {
    return std::isfinite(sighting.bearing) && std::isfinite(sighting.distance) &&
           std::isfinite(sighting.bearingSigma) && std::isfinite(sighting.rangeSigma) &&
           std::isfinite(robot.x) && std::isfinite(robot.y) && std::isfinite(robot.yaw) &&
           sighting.distance > 0 && sighting.bearingSigma > 0 && sighting.rangeSigma > 0;
}

cv::Vec2f BallPredictor::worldOf(const Sighting& sighting, const Pose& robot) {
    const float angle = robot.yaw + sighting.bearing;
    return {robot.x + sighting.distance * std::cos(angle), robot.y + sighting.distance * std::sin(angle)};
}

cv::Matx22f BallPredictor::noiseOf(const Sighting& sighting, const Pose& robot, float range) {
    // the camera says where the ball is in a direction well, and how far poorly. The error of
    // the position is an ellipse along the line of sight, so it is turned with the direction
    const float angle = robot.yaw + sighting.bearing;
    const float c = std::cos(angle), s = std::sin(angle);
    const float rangeSigma = sighting.rangeGrowth > 0 ? rangeNoise(range, sighting.rangeGrowth) : sighting.rangeSigma;
    const float along = rangeSigma * rangeSigma;
    const float cross = range * sighting.bearingSigma + POSE_SIGMA;
    const float across = cross * cross;
    return cv::Matx22f(along * c * c + across * s * s, (along - across) * c * s,
                       (along - across) * c * s, along * s * s + across * c * c);
}

float BallPredictor::slowingTime(float unseenBefore, float dt) {
    return std::max(unseenBefore + dt - FRICTION_GRACE_SECONDS, 0.0f) - std::max(unseenBefore - FRICTION_GRACE_SECONDS, 0.0f);
}

// the speed and distance rolled over the time the ball is slowing down
static void slowing(float slowSeconds, float dt, float& fade, float& reach) {
    // the speed fades as exp(-t/tau): the ball rolls tau * (1 - exp(-t/tau)) times its speed
    // farther, a closed form that holds for any time, also a long one while the ball is unseen
    fade = std::exp(-slowSeconds / BallPredictor::FRICTION_SECONDS);
    reach = (dt - slowSeconds) + BallPredictor::FRICTION_SECONDS * (1 - fade);
}

cv::Vec4f BallPredictor::rolled(const cv::Vec4f& state, float dt, float unseenBefore) {
    float fade, reach;
    slowing(slowingTime(unseenBefore, dt), dt, fade, reach);
    return {state[0] + reach * state[2], state[1] + reach * state[3], fade * state[2], fade * state[3]};
}

void BallPredictor::propagate(cv::Vec4f& state, cv::Matx44f& covariance, float dt, float unseenBefore) {
    float fade, reach;
    slowing(slowingTime(unseenBefore, dt), dt, fade, reach);
    cv::Matx44f transition = cv::Matx44f::eye();
    transition(0, 2) = transition(1, 3) = reach;
    transition(2, 2) = transition(3, 3) = fade;

    // a ball that rolls may change its mind more than a resting one: white acceleration, per
    // axis, with the usual position/velocity coupling
    const float q = Q_STILL + Q_PER_SPEED * std::hypot(state[2], state[3]);
    const float pp = q * dt * dt * dt / 3, pv = q * dt * dt / 2, vv = q * dt;
    const cv::Matx44f noise(pp, 0, pv, 0,
                            0, pp, 0, pv,
                            pv, 0, vv, 0,
                            0, pv, 0, vv);

    state = rolled(state, dt, unseenBefore);
    covariance = transition * covariance * transition.t() + noise;
}

BallPredictor::Estimate BallPredictor::estimateOf(const cv::Vec4f& state, const cv::Matx44f& covariance, const Pose& robot) {
    Estimate estimate;
    const float dx = state[0] - robot.x, dy = state[1] - robot.y;
    estimate.bearing = CameraGeometry::wrapAngle(std::atan2(dy, dx) - robot.yaw);
    estimate.distance = std::hypot(dx, dy);
    estimate.sigma = std::sqrt(std::max((covariance(0, 0) + covariance(1, 1)) / 2, 0.0f));

    // noise in the distance moves the velocity estimate of a resting ball around too, so it
    // takes a speed that is large and larger than what the filter itself says it may be off by
    const float speed = std::hypot(state[2], state[3]);
    cv::Matx22f inverse;
    if (speed >= MOVING_SPEED && invert(covariance.get_minor<2, 2>(2, 2), inverse) &&
        quadratic(inverse, cv::Vec2f(state[2], state[3])) >= MOVING_CHI2) {
        estimate.moving = true;
        estimate.speed = speed;
    }
    return estimate;
}

void BallPredictor::reset() {
    started = false;
    sinceSighting = 0;
    state = cv::Vec4f::zeros();
    covariance = cv::Matx44f::zeros();
}

void BallPredictor::start(const Sighting& sighting, const Pose& robot, float speedSigma) {
    if (!usable(sighting, robot)) return;
    if (!std::isfinite(speedSigma) || speedSigma <= 0) speedSigma = START_SPEED_SIGMA;
    const cv::Vec2f position = worldOf(sighting, robot);
    const cv::Matx22f noise = noiseOf(sighting, robot, sighting.distance);
    state = cv::Vec4f(position[0], position[1], 0, 0);
    covariance = cv::Matx44f::zeros();
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) covariance(i, j) = noise(i, j);
    }
    covariance(2, 2) = covariance(3, 3) = speedSigma * speedSigma;
    sinceSighting = 0;
    started = true;
}

void BallPredictor::advance(float dt) {
    if (!started || !std::isfinite(dt) || dt <= 0) return;
    propagate(state, covariance, dt, sinceSighting);
    sinceSighting += dt;
}

float BallPredictor::gateDistance(const Sighting& sighting, const Pose& robot) const {
    const float nothing = std::numeric_limits<float>::infinity();
    if (!started || !usable(sighting, robot)) return nothing;
    const cv::Vec2f miss = worldOf(sighting, robot) - cv::Vec2f(state[0], state[1]);
    cv::Matx22f inverse;
    if (!invert(positionBlock(covariance) + noiseOf(sighting, robot, sighting.distance), inverse)) return nothing;
    return quadratic(inverse, miss);
}

bool BallPredictor::accepts(const Sighting& sighting, const Pose& robot, float unseenSeconds) const {
    if (!(gateDistance(sighting, robot) < GATE_CHI2)) return false;
    // The first test widens as the estimate grows unsure while the ball is unseen, without
    // end. A blob far from where the ball can have rolled must not be taken for it then: the
    // sighting has to be inside an ellipse around the estimate. Across the line of sight it
    // reaches GATE_BASE plus what the ball may have rolled while unseen, the bearing is
    // good. Along it, it reaches farther by a few times the noise of the distance, so that
    // a ball that really is there is not turned down only because its distance is noisy,
    // and by as much as the estimate itself is unsure of there (after a first sighting that
    // was far off, the ball must be found again)
    const cv::Vec2f miss = worldOf(sighting, robot) - cv::Vec2f(state[0], state[1]);
    const float unseen = std::isfinite(unseenSeconds) ? std::max(unseenSeconds, 0.0f) : 0.0f;
    const float rolledAway = std::hypot(state[2], state[3]) * unseen;
    const float angle = robot.yaw + sighting.bearing;
    const float c = std::cos(angle), s = std::sin(angle);
    const float along = miss[0] * c + miss[1] * s;
    const float across = -miss[0] * s + miss[1] * c;
    const float acrossReach = GATE_BASE + GATE_PER_SPEED * rolledAway;
    const float stateAlong = c * c * covariance(0, 0) + 2 * c * s * covariance(0, 1) + s * s * covariance(1, 1);
    const float alongReach = acrossReach + GATE_RANGE_SIGMAS * std::hypot(sighting.rangeSigma, std::sqrt(std::max(stateAlong, 0.0f)));
    return (along / alongReach) * (along / alongReach) + (across / acrossReach) * (across / acrossReach) < 1;
}

void BallPredictor::correct(const Sighting& sighting, const Pose& robot) {
    if (!started || !usable(sighting, robot)) return;
    const cv::Vec2f measured = worldOf(sighting, robot);
    cv::Matx22f noise = noiseOf(sighting, robot, sighting.distance);
    const cv::Matx22f predicted = positionBlock(covariance);
    const cv::Vec2f innovation = measured - cv::Vec2f(state[0], state[1]);

    cv::Matx22f inverse;
    if (!invert(predicted + noise, inverse)) return;
    // The noise of the distance grows with the distance, and the distance of the sighting is
    // noisy itself: a sighting that is too short would be taken for the more certain one, and
    // the estimate would be pulled short. So the noise is worked out for where the ball most
    // likely is, with the first noise for the gain, not for where this sighting says it is
    const cv::Vec2f likely = cv::Vec2f(state[0], state[1]) + predicted * (inverse * innovation);
    noise = noiseOf(sighting, robot, std::max(std::hypot(likely[0] - robot.x, likely[1] - robot.y), MIN_NOISE_RANGE));
    if (!invert(predicted + noise, inverse)) return;
    const float distance = quadratic(inverse, innovation);
    if (distance > OUTLIER_CHI2) {
        // a sighting that is much farther off than it should be (a wrong distance from a
        // blurred or half hidden ball) is trusted less the farther it is, so that it bends
        // the estimate a little but cannot throw it
        noise *= distance / OUTLIER_CHI2;
        if (!invert(predicted + noise, inverse)) return;
    }

    // gain K = P H^T S^-1, H picks the position out of the state
    const cv::Matx<float, 4, 2> gain = covariance.get_minor<4, 2>(0, 0) * inverse;
    cv::Matx<float, 2, 4> pick = cv::Matx<float, 2, 4>::zeros();
    pick(0, 0) = pick(1, 1) = 1;
    state += gain * innovation;

    // the Joseph form keeps the covariance symmetric and positive over thousands of frames
    const cv::Matx44f keep = cv::Matx44f::eye() - gain * pick;
    covariance = keep * covariance * keep.t() + gain * noise * gain.t();
    covariance = (covariance + covariance.t()) * 0.5f;

    sinceSighting = 0;
    const float speed = std::hypot(state[2], state[3]);
    if (speed > MAX_BALL_SPEED) {
        state[2] *= MAX_BALL_SPEED / speed;
        state[3] *= MAX_BALL_SPEED / speed;
    }
}

BallPredictor::Estimate BallPredictor::now(const Pose& robot) const {
    if (!started) return {};
    return estimateOf(state, covariance, robot);
}

BallPredictor::Estimate BallPredictor::ahead(float seconds, const Pose& robot) const {
    if (!started) return {};
    if (!std::isfinite(seconds) || seconds <= 0) return estimateOf(state, covariance, robot);
    cv::Vec4f later = state;
    cv::Matx44f spread = covariance;
    propagate(later, spread, seconds, sinceSighting);
    return estimateOf(later, spread, robot);
}

std::vector<cv::Point2f> BallPredictor::path(float seconds, int steps) const {
    std::vector<cv::Point2f> points;
    if (!started || steps < 1 || !std::isfinite(seconds) || seconds < 0) return points;
    points.reserve(steps + 1);
    for (int i = 0; i <= steps; i++) {
        const cv::Vec4f at = rolled(state, seconds * static_cast<float>(i) / static_cast<float>(steps), sinceSighting);
        points.emplace_back(at[0], at[1]);
    }
    return points;
}
