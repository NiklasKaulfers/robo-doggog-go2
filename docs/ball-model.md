# Tennis ball detection and training a model on your own photos

Three ways to find the ball, the first one that is available is used (`BallDetector`):

1. **A trained model**, `code/res/ball_detector.onnx`, if it exists and runs on the installed
   OpenCV. This is what the steps below produce, trained on photos of your ball.
2. **The color and shape of the ball**, if there is no model. Needs nothing.
3. (a stock COCO model also works as the model in 1, see "Without training")

The app logs which one it uses (`detecting balls with the trained model ...` or `... by color`),
and `ballcheck` prints it too.

## How good is the color detection?

Measured on 15 real photos of tennis balls (public photos from Wikimedia Commons, unlabeled,
looked at by eye): it finds a ball in 8 of them, every circle on a ball, no false alarms. It
finds nothing when

- the ball is olive on grass (the dog photos): grass has the same color as the ball
- the ball is faded white or grey: there is no yellow to find
- the ball is mixed up with its reflection or touches other balls

The robot's camera, light and floor will differ from these photos. A model trained on photos
of your ball from the robot's camera is the fix for all of these, and is what the rest of this
page is about.

## Where the photos go

**`code/res/balls/`**, in this repository (the folder exists, git ignores what is in it).
Everything goes there together: the photos and, next to each, its labels. Nothing in the tools
ever deletes or changes your photos.

## Step by step

### 1. Put the photos in

- **From an iPhone (HEIC):** copy the `.heic` files into `code/res/balls/`, then, from the
  `code` folder:

  ```
  tools/ball-training/import_photos.sh
  ```

  It writes an upright `.jpg` next to every `.heic` (the tools read jpg, png and bmp, not
  HEIC); the HEIC files stay. The first run sets up a small Python environment (needs internet
  once). Label the `.jpg` files.
- **From the robot's own camera:** run `./build/app --balls --record ./recorded` (a picture a
  second, at most 1000 per run, they may show people) and copy the pictures to `code/res/balls/`.
  Pictures from the robot's camera (low, wide, a bit blurry while walking) are worth more than
  phone photos, because that is what the detection has to work on. A mix is best.

What the photos need: the ball at all distances (0.3 m to 3 m), in the middle and at the edges,
partly hidden, on different floors and in different light. **And photos without a ball**, at
least a fifth of them: empty rooms and the things that fooled the color detection (a lime, a
yellow toy). 30 photos is enough for a first try and first numbers; for something to rely on,
hundreds.

### 2. Label them

One class, a box around each ball. Next to `photo.jpg` goes `photo.txt` with a line per ball,
`0 x y width height` as fractions of the photo (the YOLO format). A photo with no ball gets an
**empty** `photo.txt`.

To not start from nothing, let the color detection draft the labels, then correct them:

```
./build-tools/ballcheck ./res/balls --color --write-labels --out ./checked
```

It writes a `.txt` for each photo where it found a ball (never for the others: nothing found
does not mean no ball) and draws what it found into `./checked/`. Look at every picture there:
delete or fix wrong labels, and label the balls it missed (a labeling tool such as Label
Studio, CVAT or labelImg, any that writes the YOLO format). A model learns exactly what the
labels say, wrong ones included.

### 3. Train

On the computer you train on, not the robot, from the `code` folder:

```
tools/ball-training/train.sh
```

It keeps a fifth of the photos back, trains a small YOLOv8n model starting from the stock one
(100 epochs, `EPOCHS=30 tools/ball-training/train.sh` for a shorter try), exports it to ONNX and
copies it to `code/res/ball_detector.onnx`. The first run downloads the training tools into
`ball-training-work/` (git ignores it) and takes a few minutes longer. How long the training
takes depends on the computer, an hour on a laptop CPU is possible with hundreds of photos.

### 4. Check it

The held-back photos are copied to `ball-training-work/held-out/`, with their labels. The same
photos, before and after:

```
./build-tools/ballcheck ./ball-training-work/held-out --color --out ./checked-color
./build-tools/ballcheck ./ball-training-work/held-out --out ./checked-model
```

`ballcheck` lists what was found, missed and wrongly found per photo, and the share of balls
found (recall) and of detections that were right (precision). `--out` draws the detections
(green right, red wrong) and the labels (blue found, orange missed) into each photo. If the new
model is not clearly better, the photos or labels need work, not the code.

### 5. Put it on the robot

Copy `code/res/ball_detector.onnx` into the robot's `code/res/` folder (inside the devcontainer,
next to `movenet-multipose.tflite`), then start the app in ball mode as before. It logs
`detecting balls with the trained model ball_detector.onnx (640 px)`. If it says the model
"cannot be used", the message says why, and the color detection is used meanwhile.

## What the model has to be

An **Ultralytics YOLO detector** (YOLOv8 / YOLO11) exported to **ONNX** without NMS inside:
output `1 x (4 + classes) x N`, or the transposed. One class, `ball` (`train.sh` makes that).
The input size, a multiple of 32, is found by trying 640 first, then 960, 1280 and smaller
ones. At 640 a ball 2 m away is about 4 px across and farther away is lost; a model at 960 or
1280 sees farther but is slower, and the loop runs every 100 ms. How fast it is on the Jetson
has to be measured there. Ultralytics' code and the models trained with it are under the
AGPL-3.0 licence (or a paid one), which matters if the robot's software is ever shared.

## Without training: the stock COCO model

The stock 80-class YOLO model, exported and renamed, also works: its class "sports ball" is
used.

```
yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12 simplify=True
cp yolov8n.onnx code/res/ball_detector.onnx
```

It is only a baseline: on the 15 photos above it found a ball in 1 (it is built for small balls
in sports scenes, not close-ups near the ground), though it finds the soccer ball in the usual
football sample photo. The color detection does better on those photos.

## What was tested

- The color detection on the 15 real photos above (numbers there), and on drawn balls of every
  size and drawn things that are not balls (`balltest`).
- The model path (loading, finding the input size, the letterbox, reading the output, merging
  double boxes, the fallback to color) with a real YOLOv8n export on OpenCV 5.1.0 on a Mac.
- `ballcheck` counting found, missed and false detections, `--write-labels`, the HEIC import
  (a HEIC and one whose rotation is only a flag in the file) and the whole of `train.sh` on a
  small drawn set.
- **Not** tested: a model trained on real photos of a ball, the Jetson's OpenCV, how fast the
  model is on the Jetson, and the robot running any of it.
