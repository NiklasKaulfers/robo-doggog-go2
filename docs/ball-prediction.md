# Tennis ball prediction

What the robot does when the ball rolls or the detector misses it, and how far it is allowed
to go on its own while it does. Code: `code/src/follow/BallPredictor.{h,cpp}` (the estimate) and
`code/src/follow/BallPlanner.{h,cpp}` (what the robot does with it). Tests: `balltest`
(section 7) and `ballpredicttest`.

**Status:** tested only against a simulation (below). The app builds only in the Jetson
devcontainer and nothing here has run on the robot. The constants are a first guess that
fits the simulated noise, see "Known limits".

## What and why

Before, the planner only knew where the ball was in the last picture. A ball that rolled was
steered to where it *was*, so the robot ran behind it, and a ball the detector missed was
followed for 1 s by shifting the last position with the robot's own turning and walking. A ball
that rolled on out of the picture, or behind a box, was lost.

Now the planner keeps an estimate of where the ball is **and how fast it moves**, in a fixed
frame (the robot's odometry), also while the ball is not seen. With it the robot:

- meets a ball that rolls where it will be in a moment, instead of where it is (the lead),
- goes on toward where a ball that was rolling must be by now, for up to 3 s (1 s for one that
  rested), slower and slower, so the camera sees it again,
- turns toward the side a ball went when the chase did not find it,
- takes the ball up again at once, without a new confirmation, when it shows up where it is
  expected.

Distances still come from the size of the ball, so none of this is precise (see "Known
limits"). The robot is never faster and never closer to the ball than before the estimate was
there. It goes on without seeing the ball for longer than before only for a ball that was
rolling (3 s instead of 1 s), within the safety bounds.

## The estimate (`BallPredictor`)

A Kalman filter on `[x, y, vx, vy]`: the ball's position and velocity on the ground.

**Why the odometry frame.** The robot turns and walks all the time. Relative to the robot a
resting ball seems to move, and the filter would have to be told every step what the robot did.
In a fixed frame a resting ball is still, and the robot's own motion only enters through the
pose that is passed in with each sighting (the app passes the measured odometry, the pose of
the camera frame, read before the slow detection). The planner turns the estimate back into
bearing and distance relative to the robot, which is what it works with. A ball in the air is
tracked by where it is over the ground; the camera's offset on the robot is ignored.

**Noise.** A sighting is two numbers with very different quality:

- the **bearing** comes from the column in the picture and is good (0.02 rad),
- the **distance** comes from the size of the ball in pixels, 1 / size, and is poor: 6% of the
  distance plus the error of the radius in pixels (0.0012 of the frame width, 1.5 px at 1280),
  never trusted closer than 3 cm. For a ball 2 m away the simulation sees it up to 17% off.

The robot's own pose is trusted to 0.03 m (`POSE_SIGMA`).

So the noise of a sighting is a long ellipse along the line of sight, rotated into the odometry
frame. A noisy size also makes the distance too long on average (by the square of the size
error over the size), which `sighting()` takes off again, and the noise is worked out for where
the ball is thought to be, not where the size says it is, so a too short and a too long distance
pull the estimate equally little.

**Gating.** A sighting is "the ball that is followed" (`accepts()`) if it is within
`GATE_CHI2` (three standard deviations for two degrees of freedom) of the estimate, which grows
less certain while the ball is unseen, and inside an ellipse around it (`GATE_BASE` plus
`GATE_PER_SPEED` times the distance rolled while unseen across the line of sight, and
`GATE_RANGE_SIGMAS` times the noise of the distance along it). The ellipse is a cap: it keeps a
stray blob from being taken for the ball once the filter has become unsure. A sighting between
`OUTLIER_CHI2` and the gate counts for less the farther it is.

**`moving`.** The planner only leads a ball that is `moving`: faster than `MOVING_SPEED`
(0.2 m/s) *and* a speed that large is not just noise (`MOVING_CHI2`, 99%). A resting ball seen
at 2 m, with a distance that jumps by 17%, must not be taken for a rolling one. The velocity may
wander (`Q_STILL`), but not more for a faster ball (`Q_PER_SPEED` is 0): along the line of
sight the speed is learned slowly, and the more it may change, the less the filter can be sure
of it.

**Unseen.** While a sighting is missing the estimate moves on and its position gets less
certain. After `FRICTION_GRACE_SECONDS` (0.1 s, a few missed frames) the speed fades with a time
constant of `FRICTION_SECONDS` (0.8 s), like a ball that rolls to a stop: 1 m/s rolls about
0.8 m. While the ball *is* seen the model does not slow it down; the sightings say how fast it
is, and a model that pulls toward rest makes the estimate lag behind a ball that rolls evenly.

A new ball starts at rest where it is seen, with `START_SPEED_SIGMA` (0.3 m/s) of doubt. The
speed is clamped to `MAX_BALL_SPEED` (2 m/s).

## What the planner does with it (`BallPlanner`)

Phases are the same as before, Waiting, Following, Lost, Waiting.

- **Lead.** In Following with the ball seen and `moving`, the robot steers to where the ball
  will be in `(distance - STOP_DISTANCE) / INTERCEPT_SPEED` seconds (at most `MAX_LEAD_SECONDS`
  = 1 s), but no farther than `MAX_LEAD_DISTANCE` = 0.8 m from where it is now. A ball that
  rests is walked up to as before. A ball that is closer than `STOP_DISTANCE` (0.5 m) is never
  walked up to, whatever the aim is.
- **Chase while unseen.** The ball is not detected: if it rested, the robot goes on toward
  where it is for `HOLD_SECONDS` (1 s); if it rolled, toward where the estimate has it now,
  for up to `MAX_CHASE_SECONDS` (3 s). The speeds fade linearly to zero with the time and with
  how much more uncertain the position has become since the ball was last seen
  (`SIGMA_GROWTH_LIMIT` = 0.8 m). A ball that rolled keeps at least `TURN_FLOOR` (half) of the
  turning speed so the robot can follow it when it no longer walks. Right at the robot
  (`NEAR_AIM` = 0.2 m) the direction is not used.
- **Lost look.** After the chase the robot turns toward the side the ball went (for a ball
  that rolled, the side where the path ends, not where it was last seen) at 0.3 rad/s for up to
  `LOST_TURN_SECONDS` (1.5 s), unless the ball vanished near the middle (reached, covered,
  picked up), then it stands still. After that it waits for a ball again.
- **Taking the ball up again.** `pick()` first takes the sighting that matches the estimate (the
  gate above). If there is none and the ball was last seen less than `PICTURE_REGAIN_SECONDS`
  (0.5 s) ago (or there is no estimate), the sighting closest to where the ball was in the
  *picture* is looked at, within a quarter of the frame width (`SAME_BALL_GATE`). Without an
  estimate it is taken at once. With one, the first frame in which the estimate turns down such
  a sighting counts as a frame in which the ball was not seen (a wrong size, a half hidden
  ball: the estimate goes on and keeps the speed it learned). Only when the next frame is turned
  down too (`REJECTIONS_BEFORE_RESTART` = 2) the sighting is taken and the estimate starts again
  from it, which covers a ball that was hit and rolls somewhere else than expected (it is in
  sight again one frame later). While a ball is followed no other ball takes over.
- **Pose.** With the measured pose the planner follows what the robot really did (stairs and the
  obstacle avoidance change the speeds). Without it (tests with a simulated robot) it integrates
  its own commands. If the pose jumps (more than `MAX_POSE_STEP` = 0.35 m or `MAX_POSE_YAW_STEP`
  = 0.7 rad from the step before, or is not a number) the frame has changed, the estimate is
  dropped and nothing is predicted until the ball is seen again.
- **`pause()`.** The robot was not driven by the planner (remote controller, sensor trouble).
  The estimate is dropped and nothing is predicted until the ball is seen again; the time of
  the pause does not count.

The log in the app has two new lines for a followed ball: "ball out of sight, going where it
should be" and "ball in sight again", at most one a second.

## Safety bounds

Every one of these is a constant or follows from them. `balltest` checks them over every frame
of every scenario (section S10), including the ones with a broken odometry or a remote that
takes over.

| Bound | Value | Where |
| --- | --- | --- |
| forward speed | at most 0.4 m/s, never backward | `MAX_FORWARD_SPEED`, `approach()` |
| yaw speed | at most 0.6 rad/s | `MAX_YAW_SPEED` |
| walking toward a ball | none when its estimated distance is 0.5 m or less, and none when it is more than 0.5 rad off to a side | `STOP_DISTANCE`, `TURN_FIRST_ANGLE` |
| a ball that rests, not seen | goes on for 1 s at most, fading | `HOLD_SECONDS` |
| a ball that rolled, not seen | chases for 3 s at most, fading, and not once the position is 0.8 m less certain than at the last sighting | `MAX_CHASE_SECONDS`, `SIGMA_GROWTH_LIMIT` |
| the look afterwards | 1.5 s at most, 0.3 rad/s, no walking | `LOST_TURN_SECONDS`, `LOST_TURN_SPEED` |
| walked since the ball was last seen | about 0.6 m at most (0.4 m/s fading to 0 over 3 s); `balltest` checks 0.61 m | S6 |
| turned since the ball was last seen | about 1.6 rad at most (1.1 rad chase, 0.45 rad look); `balltest` checks 1.7 rad | S6 |
| lead | looks 1 s ahead at most, aims at most 0.8 m from where the ball is | `MAX_LEAD_SECONDS`, `MAX_LEAD_DISTANCE` |
| speed of the ball | clamped to 2 m/s | `MAX_BALL_SPEED` |
| no walking on a guess | while the ball is not seen, no walking after `pause()` (remote controller, stale state) or after the pose jumped or was not a number, until the ball is seen again | `predictable`, `updatePose()` |
| obstacle avoidance and remote | untouched: the speeds are a request that goes through `drive()` as before, the remote controller overrides them | `FollowPerson` |

In the simulation the planner never walked toward an estimate of 0.5 m or less, never walked
while Waiting or Lost, and the fastest speeds it asked for were exactly 0.400 m/s and 0.600 rad/s.

**For the owner to decide:** after `pause()` (or a jump of the odometry) the Lost look can still
happen. Nothing is predicted and `x` is always 0, but if the ball was followed before and is not
seen, the planner turns for up to 1.5 s at 0.3 rad/s (0.45 rad) toward the side the ball was last
seen on. The obstacle avoidance and the remote controller still apply. If the robot must not move
by itself at all after a pause, `step()` can go straight to Waiting when the ball is not seen and
`predictable` is false. It was left as it is: it is a decision, and nothing in the simulation
needs it (S7 and S8 allow the look but measure no turning at all).

## Constants

Phases and bounds above give the safety ones; these are the ones to tune. The estimator's are at
the top of `BallPredictor.h`, the planner's in `BallPlanner.h` and the top of `BallPlanner.cpp`.

| Constant | Value | Meaning | Tune it when |
| --- | --- | --- | --- |
| `BEARING_SIGMA` | 0.02 rad | noise of the bearing | the estimate follows the ball sideways too slowly (raise: it trusts the camera less) or jitters (lower) |
| `RANGE_REL` | 0.06 | distance noise, share of the distance | the estimate of how far the ball is jumps (raise) or lags a ball that rolls toward or away (lower) |
| `RADIUS_PX_FRACTION` | 0.0012 | radius noise in px, share of the frame width | the same for balls that are far (few pixels) |
| `MIN_RANGE_SIGMA` | 0.03 m | the distance is never trusted more | very close balls |
| `RANGE_DEBIAS` | 1.0 | how much of the size bias is taken off | a resting ball seems to be too far or too close on average |
| `POSE_SIGMA` | 0.03 m | noise of the odometry | the robot's pose drifts |
| `Q_STILL` | 0.015 m^2/s^3 | how much the velocity wanders | the lead is late after the ball changes direction (raise), the speed of a resting ball jitters (lower) |
| `START_SPEED_SIGMA` | 0.3 m/s | doubt about the speed of a new ball | the first second of a ball that was just hit |
| `FRICTION_SECONDS` | 0.8 s | how fast an unseen ball slows | the chase stops short of, or runs past, where the ball ends up on the real floor (carpet: lower, tiles: higher) |
| `FRICTION_GRACE_SECONDS` | 0.1 s | no slowing for the first missed frames | |
| `MOVING_SPEED`, `MOVING_CHI2` | 0.2 m/s, 9.2 | when a ball counts as moving | the robot leads a resting ball (raise) or does not lead a rolling one (lower) |
| `GATE_CHI2`, `GATE_BASE`, `GATE_PER_SPEED`, `GATE_RANGE_SIGMAS` | 11.8, 0.5 m, 0.5, 2.0 | which sighting is the ball | a ball that really is there is turned down (widen), or a stray blob is taken for it (narrow) |
| `OUTLIER_CHI2` | 4.0 | beyond this a sighting counts for less | wrong sizes pull the estimate |
| `SAME_BALL_GATE` | 0.25 of the frame width | picture match when the estimate says no | a hit ball is lost for a moment (widen) or a blob next to it takes over (narrow) |
| `PICTURE_REGAIN_SECONDS` | 0.5 s | how long that fallback is allowed | the same |
| `REJECTIONS_BEFORE_RESTART` | 2 frames | how many sightings in a row the estimate may turn down before it starts again from the picture match | one wrong size throws the estimate (lower), or a hit ball is missed for longer (raise) |
| `INTERCEPT_SPEED` | 0.3 m/s | the speed the robot is thought to close the distance with, sets the lead time | the robot arrives before or after the ball |
| `MAX_LEAD_SECONDS`, `MAX_LEAD_DISTANCE` | 1 s, 0.8 m | lead limits | the lead overshoots (lower) |
| `HOLD_SECONDS`, `MAX_CHASE_SECONDS` | 1 s, 3 s | how long the robot goes on without sight | it gives up too soon, or goes on after the ball is gone |
| `SIGMA_GROWTH_LIMIT` | 0.8 m | the chase fades as the position gets this much more uncertain | the chase goes on when the ball can be anywhere |
| `TURN_FLOOR` | 0.5 | share of the turning speed kept while chasing a ball that rolled | the robot stops turning after a ball that rolls on |
| `LOST_TURN_SECONDS`, `LOST_TURN_SPEED`, `LOST_SIDE_ANGLE` | 1.5 s, 0.3 rad/s, 0.35 rad | the look afterwards | |

## Known limits

- **Ground plane only.** A ball that bounces or is thrown is tracked by where it is over the
  ground.
- **Distance is poor, and so is the speed along the line of sight.** About 17% at 2 m, so the
  position of a ball that is far has a metre of doubt, and a ball that rolls straight toward or
  away from the robot is learned slowly. `moving` is not reliable for such a ball, which is why
  the lead is not needed for the robot to get to it. In the simulation, with the measured pose a
  hidden ball's place was 0.04, 0.41 and 0.03 m off the ball for three seeds (0.41 m is a size
  that was 17% off); the place moved at most 0.13 m while the ball was hidden if it rested. A
  small speed that is not flagged as moving (up to about 0.3 m/s) is still moved on while
  unseen.
- **A ball seen moving for only a short time** (about 0.5 s in the simulation) is not flagged
  `moving`. If it is then hidden for longer than `HOLD_SECONDS` plus the look, it is lost and has
  to be confirmed again. A ball seen rolling for about 2 s before it goes behind a box was
  taken up again at once (hidden 1.2 s, bearing 0.25 to 0.29 rad when it came out).
- **A wrong size (about 2% of the sightings in the simulation) is a missed frame.** A ball
  closer than about 1 m has a distance that is known well enough for the estimate to turn a
  sighting that looks twice as far away down. That frame counts as one without the ball (`visible`
  is false, the learned speed is kept) and the next sighting is taken in again. Before, the
  estimate started again from that sighting, lost the speed (a chase of 1 s instead of 3 s) and
  moved by about half a metre for a frame, which also made a resting ball creep up to 0.30 to
  0.38 m (not 0.5 m) in a minute (the planner before did the same, 0.30 to 0.36 m); now it ends
  0.47 to 0.48 m. Two wrong sizes in a row restart the estimate.
- **The chase is short.** It walks 0.6 m at the most, so a ball that stops more than about 3.6 m
  from the robot is lost for good. The detector hardly sees a ball farther than 2 to 3 m at
  640 px anyway (`docs/ball-model.md`); the simulation lets it see up to 3 m.
- **The field of view is wide** (120 degrees) and the robot turns quickly, so a ball hardly ever
  leaves the picture sideways in the simulation; the common case is a ball that rolls out of
  the detector's reach, or behind something.
- **Latency is not compensated.** A picture is 100 to 200 ms old when it is used, and the pose
  is read just before the detection, not at the time the picture was taken. At 1 m/s that is
  10 to 20 cm.
- **The constants are a first guess.** They fit the simulated noise, which was made up from the
  numbers above, not measured. They need tuning with recorded frames of the real robot (`--record`
  saves them) and a real ball: the noise of the size, the latency and the floor are not known.
- **Not run on the robot.** The app builds only in the Jetson devcontainer. What was run is
  `balltest` and `ballpredicttest` on a laptop (macOS, OpenCV 5.1), with the sanitizer for
  undefined behaviour (the address sanitizer hangs there).

## Trying it

```
cmake -S code -B build-tools -G Ninja -DFOLLOW_TOOLS_ONLY=ON -DOpenCV_DIR=/opt/homebrew/lib/cmake/opencv5
cmake --build build-tools --target balltest ballpredicttest
./build-tools/ballpredicttest         # the estimator alone, under a second
./build-tools/balltest                # everything, about 40 s
./build-tools/balltest --prediction   # only the scenarios below, about 2 s
```

(`-DOpenCV_DIR` only if CMake does not find OpenCV by itself, the path is for Homebrew on a Mac.)
Both need nothing else and exit with 0 when every check passes.

**`ballpredicttest`** (the estimator alone, 36 checks for each of three noise seeds): a resting
ball is found and not taken for a moving one, a ball that rolls across or away is learned (speed,
`moving`, where it will be in 0.5 s), a ball that stops while hidden is predicted to within
0.45 m, `sigma` grows while the ball is unseen, the robot's own turning and walking does not move
the estimate, the gate takes the ball and a sighting along its line of sight but not a blob 1.1 m
to the side, a distance that is twice the real one hardly moves it, the speed is clamped, angles
wrap around, and input that is not a number changes nothing. Some figures are printed and not
checked (`not checked`).

**`balltest`, section 7** simulates the robot (the commanded speeds, executed at a fraction
of them), the ball (rolling, slowing down) and things it hides behind, and sends the planner
what a camera would: the field of view (+-1.05 rad), the bearing with 0.01 rad of noise, the
radius with 1.5 px plus 4% of noise, a 2% chance of a distance twice as far, 10 sightings a
second, and the true pose of the robot as the odometry. Every scenario runs with seeds 1, 2 and
3 and has to pass with all of them. Three of them also run through the real detector on drawn
pictures.

| Scenario | What is checked (measured, three seeds) |
| --- | --- |
| S1 a ball is hit away, ahead and to the side | it leaves the detector's reach at about 2.8 s; the robot has turned toward it while it was in view and goes on, sight again 1.3 to 1.4 s later, ends 0.50 m from it. The planner before never got it back (3.1 m away). Left and right |
| S2 a ball rolls away from the robot | caught up with, ends 0.49 to 0.50 m |
| S3 a ball rolls behind a box | hidden 1.2 s, the planner never goes to Waiting, takes the same ball at once when it comes out (bearing 0.25 to 0.29 rad), ends 0.52 to 0.53 m. Also a faster ball (0.8 m/s, hidden 1.4 s, bearing 0.46 to 0.51 rad), caught at 19 s |
| S4 a ball at rest | ends 0.49 m from it, no turning with the ball straight ahead, no lead (a speed of 0.15 m/s or more in at most 0.5% of the frames, 1 frame in 200), never closer than 0.49 m |
| S5 the detector misses 3 of 5 frames, the ball rolls | standing around far from the ball 0.5 s, then at the ball |
| S6 the ball is gone for good, left and right | Waiting again 4.6 s after the last sighting, walked at most 0.20 m, turned at most 0.67 rad, speeds 0 at the end |
| S7 the remote controller takes over while the ball is hidden | after it hands back: no walking, no chase, at most the look to the side, Waiting at the end |
| S8 the odometry jumps by a metre, or is not a number (while the ball is hidden, and in sight) | hidden: after it no walking, no chase, at most the look, Waiting at the end; in sight: it still reaches the ball (0.49 to 0.50 m) |
| S9 the robot executes only half of the speeds, the ball is hidden for 0.8 s | with the odometry the place of the hidden ball drifts at most 0.15 m (0.01 to 0.13 m measured) and a resting ball is never taken for a rolling one; without it it is (2 to 3% of the frames, 7 to 9% at 0.3 of the speed, up to 0.72 m/s), which is why the app passes the odometry |
| S11 a sighting the estimate turns down is not the ball starting over | a ball rolling across at 0.9 m/s, 0.7 m away, seen for 3 s, one wrong size: the distance it has moves by 0.02 m (0.76 m before), the speed it knows stays (0.81 m/s, 0 before), and when the ball is then hidden it goes where it should be for the 3 s of the chase (0.9 s before). A resting ball that is hit (0.4 m to the side in one frame): in sight again one frame later, never Waiting, ends 0.49 to 0.50 m. A resting ball for a minute with the wrong sizes ends 0.47 to 0.48 m (0.30 to 0.38 m before) |
| S10 the bounds above, over every frame of all runs | all finite, never backward, 0.400 m/s and 0.600 rad/s at the most |

Where a number of the plan could not be kept, it is said in a comment above the scenario in
`balltest.cpp` (S1: the ball cannot leave the camera's 120 degrees sideways because the robot
turns after it, so it leaves the detector's reach; S9: an absolute error of 0.1 m is not
possible with a distance from the size).

**The debug picture** (`./build/app --balls --debug ./debug`, one annotated frame a second,
`BallPlanner::drawDebug`):

- green circle: the ball as detected; amber: not detected, the circle is where the estimate puts
  the ball (the whole text is amber, with "predicted, not seen" after the phase),
- the fainter circles: the path of the ball for the next 2 s, as it would look in the picture,
- the thin ring around the ball's circle: one standard deviation of its position (it grows while
  the ball is unseen),
- an arrow at the left or right edge: the ball is expected outside the picture on that side,
- the first line is the phase and the distance and bearing of the ball, the second `aim` (where
  the robot steers: ahead of the ball for one that rolls), `v` (its speed) and `sigma`.
