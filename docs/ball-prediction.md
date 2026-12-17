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
limits"). The robot is never faster than before the estimate was there (it does walk right up
to the ball now: the stopping distance is 0 m, see below). It goes on without seeing the ball for longer than before only for a ball that was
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

A new ball starts at rest where it is seen, with `START_SPEED_SIGMA` (0.3 m/s) of doubt. A ball
the planner knows has moved (see "Taking the ball up again") starts with `MOVED_SPEED_SIGMA`
(1 m/s) of doubt instead, so two pictures are enough to learn most of its speed. The
speed is clamped to `MAX_BALL_SPEED` (4 m/s; it was 2, and a kicked ball can be faster). The
clamp is only on the estimate: the robot's own speeds have their own limits, and the lead is
at most 0.8 m whatever the speed.

## What the planner does with it (`BallPlanner`)

Phases are the same as before, Waiting, Following, Lost, Waiting.

- **Lead.** In Following with the ball seen and `moving`, the robot steers to where the ball
  will be in `(distance - STOP_DISTANCE) / INTERCEPT_SPEED` seconds (at most `MAX_LEAD_SECONDS`
  = 1 s), but no farther than `MAX_LEAD_DISTANCE` = 0.8 m from where it is now. With
  `STOP_DISTANCE` = 0 the lead is `distance / INTERCEPT_SPEED`, which is the full 1 s for every
  ball farther than 0.3 m; only a ball closer than that gets a shorter one. Before (stopping
  distance 0.5 m) a ball within 0.8 m got less than 1 s, so a rolling ball close by is now led
  farther (at most the same 0.8 m). It was left so: S12 passes with it, and the robot meets a
  ball that rolls past close by instead of turning after it. A ball that rests is walked up to.
- **No waiting in front of the ball.** `STOP_DISTANCE` is 0 m (it was 0.5 m): the robot walks
  right up to the ball, and may nudge it. The forward speed still tapers (`DISTANCE_GAIN` 0.5
  per m of distance, at most 0.4 m/s, never backward), so it slows down as it arrives. The
  camera does not see a ball that is very close, so the ball vanishes from the picture on the
  way (in the simulation from 0.3 m), and the chase while unseen (1 s of fading speed for a
  resting ball) ends it: Lost, then Waiting. The robot does not wait in front of the ball and
  does not walk on for long past it.
- **A ball at the nose.** Closer than `NEAR_AIM` (0.2 m) the direction of the ball is not
  turned toward (it jumps with the slightest error, and the distances are to the robot's origin,
  not the camera): the robot does not turn, and creeps on (at most 0.1 m/s, `DISTANCE_GAIN *
  0.2`) only if the ball is roughly ahead. A ball that close and 0.5 rad or more to a side or
  behind is not walked toward: the robot stands (`steer()`, for a seen ball and in the chase).
  Before, the direction was set to straight ahead there, and the robot walked at 0.08 m/s
  toward a ball at 0.17 m 0.6 to 0.9 rad to its side.
- **Chase while unseen.** The ball is not detected: if it rested, the robot goes on toward
  where it is for `HOLD_SECONDS` (1 s); if it rolled, toward where the estimate has it now,
  for up to `MAX_CHASE_SECONDS` (3 s). The speeds fade linearly to zero with the time and with
  how much more uncertain the position has become since the ball was last seen
  (`SIGMA_GROWTH_LIMIT` = 0.8 m). A ball that rolled keeps at least `TURN_FLOOR` (half) of the
  turning speed so the robot can follow it when it no longer walks. Right at the robot
  (`NEAR_AIM` = 0.2 m) it is not turned toward (see above).
- **Lost look.** After the chase the robot turns toward the side the ball went (for a ball
  that rolled, the side where the path ends, not where it was last seen) at 0.3 rad/s for up to
  `LOST_TURN_SECONDS` (1.5 s), unless the ball vanished near the middle (reached, covered,
  picked up), then it stands still. After that it waits for a ball again.
- **Taking the ball up again.** `pick()` first takes the sighting that matches the estimate (the
  gate above). If there is none and the ball was last seen less than `PICTURE_REGAIN_SECONDS`
  (0.5 s) ago (or there is no estimate), the sighting closest to where the ball was in the
  *picture* is looked at, within a quarter of the frame width (`SAME_BALL_GATE`), or, measured
  as a direction with the robot's own turning taken out, within the same angle, or as far as a
  ball can roll at `PICTURE_MATCH_SPEED` (2 m/s) in up to `PICTURE_REACH_SECONDS` (0.1 s) at the
  distance the ball was last seen at (that is farther than the quarter only for a ball closer
  than about 0.35 m). The reach is measured at the followed ball's distance, not at the distance
  of the sighting looked at: a big blob close by would otherwise reach across most of the
  picture. In the first review round the reach was 4 m/s over 0.2 s, which found a ball 0.7 m
  away that is hit 0.4 m sideways in one frame (S11), but also took blobs for the ball (S15, see
  "Known limits"). Without an
  estimate it is taken at once. With one, the first frame in which the estimate turns down such
  a sighting counts as a frame in which the ball was not seen (a wrong size, a half hidden
  ball: the estimate goes on and keeps the speed it learned). Only when the next frame is turned
  down too (`REJECTIONS_BEFORE_RESTART` = 2) the sighting is taken and the estimate starts again,
  which covers a ball that was hit and rolls somewhere else than expected (it is in sight again
  one frame later). While a ball is followed no other ball takes over.
- **A ball that passes quickly.** The planner keeps the last picture of the ball in mind, also one
  the estimate turned down (`remember()`). What follows from it, all in `pick()` and `step()`:
  - **Can two pictures be the same ball that moved?** (`howMoved()`) Only if it got no farther
    from one to the other than a ball rolls (`MAX_BALL_SPEED`, 4 m/s, for a restart from two
    pictures) in the time between: across the line of sight from the bearings, along it from
    the distances, each less what its noise can make. And its size changed by no more than
    `SAME_BALL_SIZE_RATIO` (1.8) plus what rolling explains. If it got too far sideways, it is
    somewhere else (a blob, another ball); if only the distance does not fit, it is a wrong size;
  - the picture match is looked for near the last accepted picture *or* near the one turned down
    a frame ago, if that one can be the same ball that moved at no more than `PICTURE_MATCH_SPEED`
    (2 m/s), or is a wrong size in about the same direction (within `SAME_BALL_GATE`): a ball
    that crosses the picture at 2 m/s close by moves more than a quarter of the frame width in
    two frames, but not in one. A blob beside the ball cannot become a step from which the next
    blob is reached, nor can a big blob far to a side whose size does not fit. With 4 m/s here,
    two blobs one after the other, each 20 to 24% of the width from the one before, were taken
    for the ball at 5 pictures a second (S15: 19 of 36 runs);
  - when the estimate starts again from a picture match and the two pictures can be the same
    ball that moved, it starts from both, with the speed they show (`MOVED_SPEED_SIGMA`), not
    from a ball at rest. Before, a ball that was hit or came in fast was restarted as a resting
    ball, the next picture was turned down again, and the planner went on toward where the ball
    had been;
  - **a restart from two pictures is not trusted at once** (`unconfirmedRestart`): the ball is
    not taken for one that rolls (no lead, and a chase of `HOLD_SECONDS` if it is then not seen)
    until the next picture goes on the way the two said (its speed since the last picture is
    theirs, give or take half of it and the noise of the bearings). One that does not (the two
    were a blob and the ball, the ball is back where it was) starts the estimate again at rest;
    a wrong size in between counts as a frame without the ball. Without this, a blob 15 to 22%
    of the width beside a resting ball, seen once instead of it, made the robot lead up to 0.8 m
    to the side and turn at 0.6 rad/s (S13: 49 of 60 runs while waiting, 6 of 24 while
    following). The check against the next picture compares it with the second of the two
    pictures, not with whatever was seen last (a sighting turned down in between is not one of
    them);
  - **a ball that is not followed yet is not followed from a restart that is not confirmed**:
    it is followed once the next picture says the two were the same ball. Before, a ball seen
    twice, then missed, then a blob beside it once, was followed at once, with the speed of the
    ball and the blob (3 to 4 m/s): the robot turned away from the ball and lost it (the
    reviewer's probe: 88 of 240 runs steered more than 0.3 rad off the ball, 17 turned away from
    it; S15). The price: a ball that crosses fast close by at 5 pictures a second is followed one
    picture later, 0.6 s after it is first seen instead of 0.4 s (5 of 96 runs of S12's slower
    robot; at 10 pictures a second nothing changed, 0.2 s);
  - while it is still confirming a new ball (Waiting), a picture the estimate turns down does not
    count as a missed frame if the two pictures can be the same ball that moved: it starts again
    from them at once. If they cannot, the frame counts as one without the ball. Before, a fast
    ball at 5 pictures a second was never confirmed (a missed frame broke the 3 frames in a row).
  Nothing about the steering changed: once the estimate has the speed, the lead and the chase
  while unseen do the rest.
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
| walking toward a ball | slower the closer it is (0.5 per m), none when it is 0.5 rad or more off to a side, also right at the robot (closer than 0.2 m); no stopping distance (0 m), the robot walks up to the ball | `STOP_DISTANCE`, `DISTANCE_GAIN`, `TURN_FIRST_ANGLE`, `steer()` |
| turning toward a ball | none when it is closer than 0.2 m (the direction means nothing there) | `NEAR_AIM` |
| a ball that rests, not seen | goes on for 1 s at most, fading | `HOLD_SECONDS` |
| a ball that rolled, not seen | chases for 3 s at most, fading, and not once the position is 0.8 m less certain than at the last sighting | `MAX_CHASE_SECONDS`, `SIGMA_GROWTH_LIMIT` |
| the look afterwards | 1.5 s at most, 0.3 rad/s, no walking | `LOST_TURN_SECONDS`, `LOST_TURN_SPEED` |
| walked since the ball was last seen | about 0.6 m at most (0.4 m/s fading to 0 over 3 s); `balltest` checks 0.61 m (S6, and over all 1344 runs of S12, the balls faster than 2 m/s included: 0.56 m at most) | S6, S12 |
| turned since the ball was last seen | about 1.6 rad at most (1.1 rad chase, 0.45 rad look); `balltest` checks 1.7 rad (S6, and over all runs of S12, the balls faster than 2 m/s included: 1.46 rad at most) | S6, S12 |
| lead | looks 1 s ahead at most, aims at most 0.8 m from where the ball is | `MAX_LEAD_SECONDS`, `MAX_LEAD_DISTANCE` |
| speed of the ball | the estimate is clamped to 4 m/s (it was 2); it bounds nothing the robot does | `MAX_BALL_SPEED` |
| a sighting the estimate turns down | taken for the ball only near where it was last seen (a quarter of the picture, or as far as it rolls at 2 m/s in 0.1 s), never from a blob far to a side or a chain of blobs; a ball not followed yet is not followed from two pictures before a third agrees | `pick()`, `remember()`, `PICTURE_MATCH_SPEED`, `unconfirmedRestart` |
| no walking on a guess | while the ball is not seen, no walking after `pause()` (remote controller, stale state) or after the pose jumped or was not a number, until the ball is seen again | `predictable`, `updatePose()` |
| obstacle avoidance and remote | untouched: the speeds are a request that goes through `drive()` as before, the remote controller overrides them | `FollowPerson` |

In the simulation (S10, every frame of every run, 455385 frames in 3582 runs) the planner never
walked faster than 0.5 m/s per m of the distance to where it steers (so not at all when that is
at the robot), never walked toward a place 0.5 rad or more to a side, nor toward a ball that does
not roll and is that far to a side, never walked while Waiting or Lost, and the fastest speeds it
asked for were exactly 0.400 m/s and 0.600 rad/s. With the old near-the-nose steering put back
(it walked at 0.08 m/s toward a ball 0.17 m away and 0.6 to 0.9 rad to the side), S10 fails
through S14, a ball that rolls past right beside the robot.

**Walking up to the ball:** the stopping distance is 0 m, the robot no longer waits in front of the ball and may touch or push it. Obstacle avoidance is untouched and still applies, and the remote controller still overrides; the planner never turns anything off. When the ball is reached it leaves the picture, the chase ends after at most 1 s of fading speed, and the robot stands still.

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
| `START_SPEED_SIGMA` | 0.3 m/s | doubt about the speed of a new ball | the first second of a ball that was just hit. Raising it was tried for fast balls and does not work: at 0.6 or 1.0 a resting ball is led (S4: 3.75% and 5% of the frames, limit 2%), taken for rolling (S9: 2.5% and 4.2%) and the robot's own turning moves it (`ballpredicttest`: 0.11 m, limit 0.1) |
| `MOVED_SPEED_SIGMA` | 1 m/s | doubt about the speed of a ball that starts again from two pictures (it was hit, or came in fast) | the speed of a fast ball is learned too slowly, the next picture is turned down (raise), or a ball that was taken for moved jitters (lower). From two pictures 0.2 s apart of a ball crossing at 1.5 m/s it has 1.15 m/s (0.36 m/s with 0.3); 1.5 and 2.0 changed nothing in `balltest` |
| `MAX_BALL_SPEED` | 4 m/s | the fastest a ball rolls: the clamp of the estimate, and how far two pictures may be apart for the estimate to start again from both | balls faster than that are not followed (raise) |
| `STOP_DISTANCE` | 0 m | how far from the ball the robot stops (it was 0.5 m) | 0 walks up to the ball and may nudge it; raise it to stop short again (the lead and the speed taper follow it) |
| `NEAR_AIM` | 0.2 m | closer than this the ball's direction is not turned toward | the robot twitches at a ball at its nose (raise) |
| `FRICTION_SECONDS` | 0.8 s | how fast an unseen ball slows | the chase stops short of, or runs past, where the ball ends up on the real floor (carpet: lower, tiles: higher) |
| `FRICTION_GRACE_SECONDS` | 0.1 s | no slowing for the first missed frames | |
| `MOVING_SPEED`, `MOVING_CHI2` | 0.2 m/s, 9.2 | when a ball counts as moving | the robot leads a resting ball (raise) or does not lead a rolling one (lower) |
| `GATE_CHI2`, `GATE_BASE`, `GATE_PER_SPEED`, `GATE_RANGE_SIGMAS` | 11.8, 0.5 m, 0.5, 2.0 | which sighting is the ball | a ball that really is there is turned down (widen), or a stray blob is taken for it (narrow) |
| `OUTLIER_CHI2` | 4.0 | beyond this a sighting counts for less | wrong sizes pull the estimate |
| `SAME_BALL_GATE` | 0.25 of the frame width | picture match when the estimate says no | a hit ball is lost for a moment (widen) or a blob next to it takes over (narrow) |
| `PICTURE_REACH_SECONDS`, `PICTURE_MATCH_SPEED` | 0.1 s, 2 m/s | the picture match also reaches as far as a ball can roll at this speed in this time, at the distance it was last seen at; a sighting the estimate turned down is a place to look near only if the ball can have got there at this speed | a ball hit right in front of the robot is lost (raise), blobs take over (lower). In the first review round 0.2 s and 4 m/s: a ball 0.7 m away hit 0.4 m in one frame was found again (S11), but blobs 0.55 to 0.6 rad beside a ball were taken for it (S15: 39 of 720 runs at 10 pictures a second, 72 at 5), and at 5 pictures a second two blobs in a row (19 of 36) |
| `SAME_BALL_SIZE_RATIO` | 1.8 | how much the size may change between two pictures of the same ball that moved (plus what rolling explains) | a ball rolling toward the robot is not restarted from two pictures (raise), a wrong size is (lower) |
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
  taken up again at once (hidden 1.2 s, bearing 0.25 to 0.29 rad when it came out). A ball that
  comes in fast or is hit now starts from two pictures with their speed (S12), which shortens
  this, but one picture of a ball before it is gone is still not enough.
- **A ball kicked away from right in front of the robot, with a slow detection.** With 5 pictures
  a second, a ball kicked sideways at 1.6 to 2 m/s from 0.35 to 0.45 m away leaves the 120
  degrees of the camera within one or two pictures. The planner has seen too little of it to tell
  where it went: it stops turning (0.6 to 3.3 s), ends 0.8 to 1.5 rad off the ball and goes back
  to Waiting. Not checked in S12, only shown. At 10 pictures a second it is caught (stall 0.1 s
  at most). A faster turn would help but `MAX_YAW_SPEED` stays 0.6 rad/s.
- **A detection at 3 pictures a second or fewer** does not confirm a ball that crosses at 2 m/s
  0.6 m away: it moves more than 0.5 rad from one picture to the next, beyond `SAME_BALL_GATE`,
  so no two pictures are taken for the same ball. Seen in a sweep, not a scenario. At 5 pictures
  a second it is close: such a ball moves about 0.55 rad from picture to picture. S12 checks
  that the slower robot (5 pictures a second) follows a crossing ball within 0.6 s (4 pictures):
  0.4 s in most runs, 0.6 s in 5 of 96 runs with seeds 1 to 3 (a ball not followed yet waits for
  a third picture after a restart, see "A ball that passes quickly"), and 0.8 s with seed 11 (2
  of 864 runs with seeds 4 to 12, a ball crossing at 2 m/s 0.6 m away: the 0.55 rad jump is
  beyond the picture match). With the picture match of the first review round (4 m/s over 0.2
  s) that run took 0.6 s, but blobs were taken for the ball (S15).
- **A ball hit hard close by is lost.** A resting ball hit 0.4 m sideways in one frame while the
  robot is 0.7 m from it (S11, started 1.4 m away) is never seen again: the planner goes back
  to Waiting and ends 1.41 m from it, with all three seeds (the planner before step 2: two of
  three). Shown, not checked. With the picture match of the first review round it was found
  again in 1 to 2 frames, but that match also took blobs 0.55 to 0.6 rad beside a ball, and two
  blobs in a row at 5 pictures a second, for the ball (S15). Started 2.2 m away (the robot 1.5
  m from it at the hit) it is in sight again one frame later.
- **A ball that is missed longer than `PICTURE_REGAIN_SECONDS`** (0.5 s) is not looked for in the
  picture any more, only where the estimate has it. At 5 pictures a second with two pictures
  dropped (0.6 s), a ball that rests 1 s and then crosses at 1 m/s 2 m away is in sight again but
  is not taken up: the robot does not turn for 1.4 s (the reviewer's probe; the planner before
  step 2 does the same). The original complaint, a ball that passes quickly and the robot stops
  turning, remains in that case.
- **The estimate's gate takes a blob close beside the ball.** A ball seen only once or twice
  has a distance the estimate is not sure of, and its gate takes a blob of the same size beside
  it as the ball: 8% of the width (Waiting, seen once: S13, in 4 of 30 runs a lead of 0.31 to
  0.41 m for a frame or two), up to 18% for a ball 0.6 m away (3 frames, up to 0.47 rad off, the
  reviewer's probe), and 15 to 20% at 5 pictures a second after a picture without anything, for
  a ball 1 m away (S15, shown: one picture steering more than 0.3 rad off with seeds 1 to 3, up
  to 4 frames and a lead of 0.24 m with seeds 4 to 12; the planner before step 2: up to 8
  frames). Not the picture match: the same before step 2.
- **Blobs that look like a fast ball.** At 5 pictures a second two blobs one after the other,
  each 20% of the width from the one before, about 1.2 m away, are 0.45 m apart in 0.2 s: a ball
  rolling at 2 m/s could do that. With seeds 4 to 12 the planner took them for the ball in 2 of
  108 runs and steered more than 0.3 rad off the ball for 10 frames (S15, shown at 5 pictures a
  second, checked at 10: none; the planner before step 2: none).
- **Two resting balls.** With the stopping distance 0 the robot walks up to one ball and may walk
  between two. The planner takes the other one when the one it follows is not seen (as before
  step 2). In the reviewer's probe (two balls 0.3 to 1 m apart, the detector alternating or
  missing one, 288 runs) 10 runs had a ball taken for one that rolls (12 before step 2), and the
  robot steered more than 0.3 rad off the first ball in 5598 frames (6920 before step 2).
- **Balls faster than 2 m/s are not checked, and many are not followed.** S12 runs every
  scenario also at 2.5, 3 and 4 m/s (192 scenarios, three seeds each), only shown. 110 of them
  miss one of the marks the checked ones have to meet: 20 at 2.5 m/s, 34 at 3 m/s and 56 at 4
  m/s, 48 of them from 0.6 m. The planner of the first review round missed 64 (6, 16 and 42),
  but with its picture match (4 m/s over 0.2 s) blobs were taken for the ball (S15); the step-2
  planner before any review missed 66. A ball that fast close by leaves the picture in a frame
  or two, and the robot turns at 0.6 rad/s at most.
- **A step longer than 0.5 s counts as 0.5 s** (`MAX_STEP_SECONDS`, a camera that stalled). With a
  detection slower than 2 pictures a second the estimate would think less time passed than did,
  and put a rolling ball short of where it is.
- **A wrong size (about 2% of the sightings in the simulation) is a missed frame.** A ball
  closer than about 1 m has a distance that is known well enough for the estimate to turn a
  sighting that looks twice as far away down. That frame counts as one without the ball (`visible`
  is false, the learned speed is kept) and the next sighting is taken in again. Before, the
  estimate started again from that sighting, lost the speed (a chase of 1 s instead of 3 s) and
  moved by about half a metre for a frame, which also made a resting ball creep closer than the
  then 0.5 m stopping distance (0.30 to 0.38 m in a minute); with the stopping distance now 0
  that is no longer a thing to measure. Two wrong sizes in a row restart the estimate.
- **The chase is short.** It walks 0.6 m at the most, so a ball that stops more than about 3.6 m
  from the robot is lost for good. The detector hardly sees a ball farther than 2 to 3 m at
  640 px anyway (`docs/ball-model.md`); the simulation lets it see up to 3 m.
- **The field of view is wide** (120 degrees) and the robot turns quickly, so a ball that rolls
  away from far hardly ever leaves the picture sideways in the simulation; the common case is a
  ball that rolls out of the detector's reach, or behind something. A ball that passes close by,
  or is kicked from close by, does (S12).
- **Latency is not compensated.** A picture is 100 to 200 ms old when it is used, and the pose
  is read just before the detection, not at the time the picture was taken. At 1 m/s that is
  10 to 20 cm. How fast the detector is on the Jetson (OpenCV DNN, CPU backend) was not
  measured; S12 runs with 10 pictures a second and with a slower robot (5 a second, 0.1 s old,
  0.15 s to reach a speed), both made up.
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

**`ballpredicttest`** (the estimator alone, 39 checks for each of three noise seeds): a resting
ball is found and not taken for a moving one, a ball that rolls across or away is learned (speed,
`moving`, where it will be in 0.5 s), a ball that stops while hidden is predicted to within
0.45 m, `sigma` grows while the ball is unseen, the robot's own turning and walking does not move
the estimate, the gate takes the ball and a sighting along its line of sight but not a blob 1.1 m
to the side, a distance that is twice the real one hardly moves it, the speed is clamped, angles
wrap around, input that is not a number changes nothing, and a ball started from two pictures
with `MOVED_SPEED_SIGMA` knows it moves (0.82 to 1.08 m/s of 1.5 after 0.2 s; 0.34 to 0.37 with
`START_SPEED_SIGMA`) while a resting one started that way is not taken for moving. Some figures are printed and not
checked (`not checked`).

**`balltest`, section 7** simulates the robot (the commanded speeds, executed at a fraction
of them), the ball (rolling, slowing down) and things it hides behind, and sends the planner
what a camera would: the field of view (+-1.05 rad), the bearing with 0.01 rad of noise, the
radius with 1.5 px plus 4% of noise, a 2% chance of a distance twice as far, 10 sightings a
second, and the true pose of the robot as the odometry. A scenario can also have a picture only
every few frames (the speeds asked for are held in between), a picture that is some frames old
(the pose is not), and a robot that reaches the speeds it is told with a time constant. Every
scenario runs with seeds 1, 2 and 3 and has to pass with all of them. Three of them also run through the real detector on drawn
pictures.

| Scenario | What is checked (measured, three seeds) |
| --- | --- |
| S1 a ball is hit away, ahead and to the side | it leaves the detector's reach at about 2.8 s; the robot has turned toward it while it was in view and goes on, sight again 1.3 to 1.4 s later, ends 0.23 to 0.24 m from it (the simulated camera loses a ball closer than 0.3 m). The planner before never got it back (3.1 m away). Left and right |
| S2 a ball rolls away from the robot | caught up with, ends 0.23 to 0.24 m |
| S3 a ball rolls behind a box | hidden 1.2 s, the planner never goes to Waiting, takes the same ball at once when it comes out (bearing 0.25 to 0.29 rad), ends 0.23 to 0.24 m. Also a faster ball (0.8 m/s, hidden 1.4 s, bearing 0.46 to 0.51 rad), caught at 19 s |
| S4 a ball at rest | ends 0.23 to 0.24 m from it and then stands still (nothing asked in the last 5 s), no turning with the ball straight ahead, taken for one that rolls (0.15 m/s or more) in 1.39% of the frames after the first second with seed 1 and never with seeds 2 and 3 (limit 5%), led in 1.25% of the frames with seed 1 (limit 2%; the committed planner had 0.51%, measured in review), never closer than 0.1 m (no running over it) |
| S5 the detector misses 3 of 5 frames, the ball rolls | standing around far from the ball 0.5 s, then at the ball |
| S6 the ball is gone for good, left and right | Waiting again 4.6 s after the last sighting, walked at most 0.20 m, turned at most 0.61 rad, speeds 0 at the end |
| S7 the remote controller takes over while the ball is hidden | after it hands back: no walking, no chase, at most the look to the side, Waiting at the end |
| S8 the odometry jumps by a metre, or is not a number (while the ball is hidden, and in sight) | hidden: after it no walking, no chase, at most the look, Waiting at the end; in sight: it still reaches the ball (0.23 to 0.24 m) |
| S9 the robot executes only half of the speeds, the ball is hidden for 0.8 s | with the odometry the place of the hidden ball drifts at most 0.15 m (0.01 to 0.13 m measured) and a resting ball is never taken for a rolling one; without it it is (2 to 3% of the frames, 7 to 9% at 0.3 of the speed, up to 0.72 m/s), which is why the app passes the odometry |
| S11 a sighting the estimate turns down is not the ball starting over | a ball rolling across at 0.9 m/s, 0.7 m away, seen for 3 s, one wrong size: the distance it has moves by 0.02 m (0.76 m before), the speed it knows stays (0.81 m/s, 0 before), and when the ball is then hidden it goes where it should be for the 3 s of the chase (0.9 s before). A resting ball that is hit (0.4 m to the side in one frame, 4 m/s for that frame, then 0.6 m/s), 2.2 m away at the start: in sight again one frame later, never Waiting before it has got to the ball, ends 0.23 to 0.24 m. The same ball 1.4 m away at the start (the robot is 0.7 m from it when it is hit) is a known limit, shown and not checked: never seen again, Waiting, 1.41 m away at the end, with all three seeds (see Known limits). A resting ball for a minute with the wrong sizes ends 0.23 to 0.24 m and stands still at the end |
| S12 a ball passes quickly: it crosses in front of the waiting robot, or a ball the robot follows (resting 0.6 to 2 m ahead) is kicked sideways. Left and right, 0.8 to 2 m/s, on lines 0.6, 1.0, 1.5 and 2.0 m ahead, slowing at 0.4 m/s^2; rolls on, or stops 0.5 s after it left the picture; with 10 pictures a second, and with a slower robot (5 a second, 0.1 s old, 0.15 s to reach a speed). Also at 2.5, 3 and 4 m/s, only shown. 1344 runs | followed 0.2 s after it is first seen (3 pictures); the slower robot within 0.6 s (4 pictures: 0.4 s in most runs, 0.6 s in 5 of 96, the price of not following a restart before a third picture agrees; the limit was 0.4 s); the longest time without turning while the ball is more than 0.35 rad to a side, not counting frames in which it leads a ball it knows rolls to a place roughly ahead (the ball comes to it): crossing 0 s, kicked 0.1 s (0.3 s slower robot), limit 0.5 s; never turning away from a ball it does not see; at the end of the chase the ball is at most 0.31 rad off its heading (limit 0.5); every ball that came to rest within 2.5 m is reached (0.22 to 0.25 m); walked at most 0.56 m and turned at most 1.46 rad after the last sighting (over all runs, the faster balls too). The planner before step 2 failed 28 of its 38 checks: a ball crossing at 2 m/s 0.6 m away was lost after 0.2 s and turned away from (18 frames, 2.16 rad off at the end), a kicked ball was left standing 3.4 s (3.7 s with the slower robot) and 1.5 rad off, and with the slower robot 11 crossing balls were never confirmed. With seeds 4 to 12 one scenario fails (the slower robot, a ball crossing at 2 m/s 0.6 m away, seed 11: 0.8 s, see Known limits). Kicked from 0.6 m at 1.6 m/s or more with the slower robot is out of reach, shown and not checked (see Known limits) |
| S13 a blob beside a resting ball, of the same size, seen instead of the ball: once while the robot waits (8 to 22% of the width to either side, ball 0.8 to 2.5 m away), or twice in a row while it follows (10 and 20%, ball 1 and 2 m) | from the blob to a second later no lead (0 m, limit 0.1 m) and the ball never taken for one that rolls; it ends at the ball (0.22 to 0.25 m). The step-2 planner before the review fixes led up to 0.8 m to the side for up to 10 frames, in 49 of 60 runs while waiting and 6 of 24 while following. What carries this scenario is that a restart from two pictures is not taken for a rolling ball before a third agrees: with `howMoved()` always saying "the same ball" it still passes (S15 is what catches that). A blob 8% beside a ball seen once is only shown (see Known limits) |
| S14 a ball rolls past right beside the robot (0.15 and 0.25 m to the side, 0.5 and 1 m/s) | covered by S10; it is shown how far the robot walked once the ball was beside it (0 to 0.16 m) |
| S15 a blob where the ball was missed, at 10 and 5 pictures a second: (a) waiting, the ball seen twice, (one picture without anything,) then a blob of the same size 10 to 30% of the width beside it once, then the ball; (b) followed (1 to 2.8 m), the ball missed in 1 to 3 pictures and a blob 0.55 to 1 rad to a side, as big as a ball 0.15 to 0.8 m away; (c) followed, the ball missed in 2 pictures and two blobs stepping away from it, 20 or 24% of the width each; (d) the same pictures from a real ball kicked from rest at 1.5 or 2 m/s, waiting or followed | (a), (b), (c): never steering more than 0.3 rad off the ball (while it is farther than 0.45 m), no lead, (a) ends at the ball; (d) followed in sight and known to roll within 8 pictures of the kick (at most 6 with seeds 1 to 3, 7 with seeds 4 to 12). Shown, not checked: (c) at 5 pictures a second and the gate case of (a) (see Known limits), kicks at 2 m/s from 1 m with the slower detection (like S12). What each part catches (10 and 5 pictures a second): with `howMoved()` always "the same ball", (c) fails in 24 of 36 runs; without the second review's picture-match fix (the reach measured at the candidate's distance, and a far wrong size kept as a place to look; either half alone is enough) (b) fails in 96 and 102 of 720 runs; following a restart before a third picture agrees fails (a) in 38 of 192 and 69 of 177 runs; with `howMoved()` always "somewhere else", (d) fails in 6 of 72 and 13 of 60 runs; with the picture match of the first round (4 m/s over 0.2 s), (b) fails in 39 and 72 runs and (c) at 5 pictures a second shows 19 of 36. The planner before step 2 passes (a) to (c) and fails (d) in 6 and 13 runs |
| S10 the bounds above, over every frame of all runs (455385 frames in 3582 runs) | all finite, never backward, 0.400 m/s and 0.600 rad/s at the most, never faster than the taper allows for where it steers, never walking toward a place (or a ball that does not roll) 0.5 rad or more to a side, no motion while Waiting, no walking while Lost |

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
