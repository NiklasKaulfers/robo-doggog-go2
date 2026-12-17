# Robo Doggo Logic
for the dawg

The Go2 follows one person. It recognizes them by their face (from photos you give it)
and, once it has seen them, by their clothes, so it keeps following them from behind
and tells them apart from other people. Without photos it follows a tennis ball
instead. Movement always goes through the robot's obstacle avoidance, and the remote
controller always has priority.

## Running

Build on the Go2's Jetson (inside the devcontainer), then from the `code` folder:

```
./build/app                       # follows the person in ./res/target, or a tennis ball if there are no photos
./build/app /path/to/photos       # photos of the person to follow
./build/app --balls               # follow a tennis ball even if there are photos
./build/app --balls --record ./rec  # also save the camera's pictures, to train the ball model on
./build/app --no-target           # ignore ./res/target, follow the first person seen
./build/app --debug ./debug       # also write an annotated camera frame per second
```

### Photos of the person

Put a few jpg/png photos of the person in `code/res/target/` (the folder is ignored by
git). What works best:

- 3 to 8 photos, face at least 40 px wide, ideally a few hundred
- different angles (frontal, slightly left/right) and lighting (indoor, daylight)
- only that person up front; if there are other faces, the largest face is used
- no sunglasses, no heavy motion blur

Check them without the robot (also builds on a laptop with OpenCV, see below):

```
./build/facecheck ./res/target                    # how well the photos agree with each other
./build/facecheck ./res/target ./debug            # which faces in the debug frames would match
./build/facecheck ./res/target photo.jpg --out ./checked
```

All photos should be similar to each other with at least 0.363 (OpenCV's SFace
threshold). A photo that is below that with every other one is probably a bad photo or
another person, and the app warns about it when loading.

### What happens

- **With photos**: the robot waits until it sees a face that matches. Only then does it
  start following. While following, it learns how that person's clothes look on its
  camera (views learned while the face matched are kept for the whole run). From then
  on the clothes recognize them from behind. Whenever their face is visible it is
  checked again.
- **Without photos** (no folder, or a folder with no jpg/png in it): the robot follows a
  tennis ball, see below. The face and pose models are not loaded.
- **`--no-target`**: the first person that stays in view for a moment is followed, and
  their face (when they look at the robot) and clothes are learned from the camera.
  From then on they are the one being recognized, just like with photos. They stay the
  target for the whole run: if they are lost before anything was learned about them,
  the robot does not pick a new "first person", only the operator reset does.
- **Tennis ball** (no photos, or `--balls`): the robot turns toward a yellow-green round
  blob and walks up to it, slowly (at most 0.4 m/s, slower the closer it gets), right up to the
  ball (no waiting in front of it, it may nudge it), and never walks backward. Obstacle avoidance
  and the remote controller apply as always. A ball has to be seen in 3 frames (a
  detector that misses it now and then, up to 0.5 s apart, is fine) before the robot
  moves, and once one is followed a bigger blob elsewhere does not take over. A ball that
  rolls is followed to where it will be in a moment, not where it was (the speed is
  estimated from the last sightings, in the robot's odometry frame), and one the detector
  misses (blur, rolled behind something, out of the picture) does not stop the robot: it
  goes on toward where the ball must be by now, slower and slower, for 1 s for a ball that
  rested and at most 3 s for one that rolled (at most about 0.6 m of walking), and takes the
  ball up again without a pause when it is seen where it is expected. A ball that passes
  quickly, or is kicked, is not taken for one at rest: the speed it shows in the last two
  pictures is used, so the robot keeps turning after it (only if the two can be the same
  ball, and it is not led, nor followed when it was not followed yet, before a third picture
  agrees: a blob beside a resting ball does not make it a fast one; balls faster than about
  2 m/s are often not followed). Only then, if the
  ball probably went off to one side, the robot turns toward that side for up to 1.5 s at
  0.3 rad/s; if it vanished in the middle (reached, covered, picked up) or the time is up,
  the robot stands still and waits for the next ball. After the remote controller drove,
  or when the odometry jumps, nothing is predicted until the ball is seen again. How it
  works, the bounds and what is still open: [docs/ball-prediction.md](docs/ball-prediction.md);
  `ballpredicttest` and `balltest` test it with a simulated ball and robot. The ball is
  found with the model `code/res/ball_detector.onnx` (a one-class YOLOv8n from Hugging Face,
  AGPL-3.0; on 28 photos taken for this project it found 23 of 25 balls with 1 false alarm), or,
  when there is no model that runs, by its color and shape, which works from about 2.5 m and
  takes any round thing of the same yellow-green (a lime, a highlighter cap) for a ball; that
  finds 20 of the 25 and nothing on grass or faded white balls. `ballcheck` counts what the
  detection finds and misses on labelled photos. Where the model is from, the numbers and how
  to try another one: [docs/ball-model.md](docs/ball-model.md). Everything else (remote controller, stairs,
  watchdogs, avoidance) is the same as when following a person.
- **Someone steps in front / people cross**: the clothes of the person being followed
  are compared every frame. If they stop looking like the target's for half a second,
  the target is dropped and searched for. A face that clearly isn't the target's drops
  them at once, and a matching face on someone else takes the target over.
- **Out of view**: the robot searches in phases. *Pursue*: it heads where the person
  was walking (predicted from their last position and speed), for at most 15 s.
  *LookAround*: one full turn on the spot, measured by how far it really turned,
  starting toward the side they left. *Sweep*: it roams inside a search area around
  where they were last seen, mostly the way they walked; the area starts at 3 m and
  grows by 0.15 m/s up to 20 m. *GaveUp*: after 10 minutes of searching it stops and
  stands, still watching. In every phase they are recognized again by their face or
  clothes anywhere in view; for the first 2 s also by simply showing up in the
  direction they went, if their clothes don't contradict it. Time under remote control
  doesn't count toward the search.
- **Remote**: any stick or button pauses the program until the remote has been idle for
  1.5 s. L1 + R1 + Y toggles exploring (roaming on its own); each press is also an
  operator reset: afterwards the next person who stays in view becomes the target
  (with photos: the person in the photos again; in ball mode: the next ball).

### Debug frames

`--debug DIR` writes `frame_00000.jpg`, ... once a second with everyone in view:
track id, face evidence (-1..1) and the latest face similarity, clothing similarity,
the head region searched for a face (yellow), the face found (green = match, red =
mismatch), and the torso/legs regions the clothes are taken from. The target has a
thick green box. The top left shows the phase (Following, Pursue, LookAround, Sweep,
GaveUp) and how long the search has been going. Every phase change is logged with its
reason (`[Follow] Following -> Pursue: lost the target, ...`). The log prints a status line every 5 s with the same numbers, use
them for tuning.

### Tuning

The thresholds are constants at the top of these files:

| What | Where |
| --- | --- |
| face match / mismatch thresholds, minimum face sizes | `code/src/ml/FaceRecognizer.h` |
| clothing: how alike to keep following (0.5), to find again (0.7), to learn (0.6) | `code/src/tracking/TargetTracker.cpp` |
| face evidence needed to be the person / to be rejected | `code/src/tracking/TargetTracker.cpp` |
| camera field of view and distance calibration | `code/src/tracking/CameraGeometry.h` |
| following distance, speeds, obstacle detours | `code/src/follow/FollowPlanner.cpp` |
| search: pursue timeout, look-around turn, sweep area and growth, total search time | `code/src/follow/FollowPlanner.cpp` |
| stairs, watchdogs | `code/src/tricks/FollowPerson.cpp` |
| histogram layout and body regions of the clothes | `code/src/ml/Appearance.cpp` |

## Code layout

```
code/src/core/        Control (movement via obstacle avoidance, remote priority), ObstacleMap (LiDAR memory, route planning)
code/src/ml/          PersonDetection (a person in frame pixels), FaceRecognizer (YuNet + SFace),
                      Appearance (clothing descriptor and model), movenet/ (pose detector via LiteRT)
code/src/tracking/    TargetTracker (who to follow: tracks everyone, accumulates face/clothing
                      evidence, picks and keeps the target), CameraGeometry
code/src/follow/      FollowPlanner (following and searching: Following, Pursue, LookAround, Sweep, GaveUp; no robot needed)
                      BallPlanner + BallPredictor (following a tennis ball, also while it is not seen: estimated speed, where it must be; no robot needed)
code/src/tricks/      FollowPerson (robot glue: camera, remote, watchdogs, stairs), Explore (roaming), TurnToPerson, SitStandApproach
code/tools/           facecheck (check photos), facetest, balltest, ballpredicttest, ballcheck (ball detection on labelled photos), trackertest, appearancetest, maptest, exploretest, followtest (offline self-tests)
code/res/             models: movenet-multipose.tflite, face_detection_yunet_2022mar.onnx, face_detection_yunet_2023mar.onnx (fallback for OpenCV 5), face_recognition_sface_2021dec.onnx
```

## Building

On the Jetson (devcontainer, OpenCV, Unitree SDK and LiteRT present):

```
cmake -S code -B code/build -G Ninja
cmake --build code/build
```

The recognition code only needs OpenCV, so the offline tools also build on a laptop:

```
cmake -S code -B build-tools -DFOLLOW_TOOLS_ONLY=ON
cmake --build build-tools
cd code && ../build-tools/trackertest      # self-test, needs ./res for the face models
cd code && ../build-tools/followtest       # follow / lose / search / find again with a simulated robot, needs ./res
```
