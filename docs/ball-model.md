# Tennis ball detection

Two ways to find the ball, the first one that is available is used (`BallDetector`):

1. **A model**, `code/res/ball_detector.onnx`, if it exists and runs on the installed OpenCV.
2. **The color and shape of the ball**, if there is no model. Needs nothing.

The app logs which one it uses (`detecting balls with the trained model ... (640 px)` or
`... by color`), and `ballcheck` prints it too.

## The model in `res/`

[RJTPP/tennis-ball-detection](https://huggingface.co/RJTPP/tennis-ball-detection) on Hugging
Face, the file `best.onnx`, downloaded 2026-12-15, **made fixed-size and simplified** (below)
and saved as `ball_detector.onnx`:

- an Ultralytics YOLOv8n export (Ultralytics 8.2.5, opset 17), one class `tennis-ball`, trained
  at 1280 px; the original takes any input size, `ball_detector.onnx` only 640 x 640; 11.6 MB
- sha256 of the download (`best.onnx`)
  `0020f0356923712947d223fcbbe053748ee862f5642c963041a6dc67ca8f910d`, of `ball_detector.onnx`
  `b32eeb156440dece750aafe237ca76796a26601bfb40131d427c599729ddaa9f`
- licence **AGPL-3.0** (the model card says so). That matters if the robot's software is ever
  shared; keep the link above as the attribution
- the model card does not say what it was trained on, nor how well it works

### Why it is not the download as it is

The download does not load on OpenCV 4.10 (the Jetson's):

```
[Concat]:(onnx_node!/model.11/Concat) ... Inconsistent shape for ConcatLayer
```

Its input is `batch x 3 x height x width`, all three open, and the importer of OpenCV 4.x
needs the shapes while reading the file, so the two inputs of the first Concat of the neck
do not match. Giving it a fixed input shape moves the failure to the detection head
(`/model.22/Split`, a split of the constant strides 8, 16, 32 that the importer does not
fold). `onnxsim` with a fixed input shape folds that away too:

```
pip install onnxsim onnxruntime
onnxsim best.onnx ball_detector.onnx --overwrite-input-shape 1,3,640,640
```

The result gives 1 x 5 x 8400 on OpenCV 4.10.0 and 5.1.0. On the 28 photos it differs from
the download (run with onnxruntime) by at most 0.003 in the box coordinates and 0.00002 in the
score, and no detection crosses the 0.35 threshold. For another size, say 1280, use
`1,3,1280,1280`, the app then finds the size by itself.

### How well it works here

Measured with `ballcheck` on the 28 labelled photos in `res/balls/` (24 with a ball, 25 balls,
4 without), none of which it was trained on, run at 640 px:

|  | balls found | false alarms |
| --- | --- | --- |
| this model | 23 of 25 (92%) | 1 (precision 96%) |
| color detection | 20 of 25 (80%) | 0 |

- The two it misses are tiny: 5 and 7 px radius, far away in `IMG_9134`. At 640 px a ball
  about 2 m away is only a few pixels across and farther is lost; the model was trained at 1280
  and may see farther if the app ran it at that size, but slower (the loop runs every 100 ms).
  That has to be measured on the Jetson, with a 1280 version of the file (see above).
- The false alarm is one ball-sized thing in `IMG_9134`. It finds nothing on the four photos
  without a ball (carpet, desk legs, boxes).
- The color detection misses balls that are large in the picture, or blurred, and is fooled by
  anything of the same yellow-green (a lime, a highlighter cap); on public photos of balls on
  grass or faded white it finds nothing.
- Models trained here on the first 28 photos (18 to 23 of them for training) were worse than
  both: 7% and 21% precision on the held-back photos. Too few photos; they are more useful as a
  test set.
- **Not tested:** the Jetson's OpenCV, how fast it is there, and the robot's own camera (low,
  wide, blurry while walking).

## Photos to check a model with

**`code/res/balls/`** (git ignores it) holds photos with, next to each, its labels: `photo.jpg`
and `photo.txt` with a line per ball, `0 x y width height` as fractions of the photo (the YOLO
format). A photo with no ball gets an **empty** `photo.txt`. Nothing in the tools ever deletes
or changes the photos.

- **iPhone (HEIC):** copy the `.heic` files in, then from the `code` folder run
  `tools/ball-training/import_photos.sh`. It writes an upright `.jpg` next to each (the tools
  read jpg, png and bmp), needs Python 3 and internet once for a small environment in
  `ball-training-work/` (git ignores it).
- **The robot's camera:** `./build/app --balls --record ./recorded` saves a picture a second
  (at most 1000 per run; they may show people). Pictures from the robot's camera are worth more
  than phone photos, because that is what the detection has to work on.
- Want: the ball at all distances (0.3 m to 3 m), in the middle and at the edges, partly
  hidden, on different floors and in different light, **and photos without a ball** (empty
  rooms and things that could fool it: a lime, a yellow toy).

## Checking

From the `code` folder:

```
./build-tools/ballcheck ./res/balls --out ./checked           # the model in res/
./build-tools/ballcheck ./res/balls --color --out ./checked   # the color detection
./build-tools/ballcheck ./res/balls --res SOME_FOLDER         # another model, in SOME_FOLDER/ball_detector.onnx
```

It lists what was found, missed and wrongly found per photo, and the share of balls found
(recall) and of detections that were right (precision). `--out` draws the detections (green
right, red wrong) and the labels (blue found, orange missed) into each photo. `--res` is how to
try another model before putting it in `res/`.

To not label from nothing, `--write-labels` drafts a `.txt` for each photo where the detection
finds a ball (never for the others: nothing found does not mean no ball). Look at every picture
and fix or delete wrong labels, and label the balls it missed; a wrong label is worse than none.

## Putting a model on the robot

Copy `code/res/ball_detector.onnx` into the robot's `code/res/` folder (inside the
devcontainer, next to `movenet-multipose.tflite`), then start the app in ball mode as before. It
logs `detecting balls with the trained model ball_detector.onnx (640 px)`. If it says the model
"cannot be used", the message says why, and the color detection is used meanwhile.

## What a model has to be

An **Ultralytics YOLO detector** (YOLOv8 / YOLO11) exported to **ONNX** without NMS inside:
output `1 x (4 + classes) x N`, or the transposed. One class for the ball. The input size, a
multiple of 32, is found by trying 640 first, then 960, 1280 and smaller ones.
**For OpenCV 4.x the input size must be fixed and the model simplified** (`onnxsim`, see above),
a straight Ultralytics export with a dynamic size fails to load there. A model with the
stock 80 COCO classes also works, its class "sports ball" is used, but it is only a baseline: on
15 public photos of tennis balls it found a ball in 1, the color detection in 8.

## What was tested

- The model on the 28 photos above (numbers there), loaded the way the app loads it, on OpenCV
  5.1.0 on a Mac.
- Loading and running `ball_detector.onnx` on OpenCV 4.10.0 (the `opencv-python-headless` build,
  on a Mac), its output against the download's under onnxruntime on the same 28 photos (see
  above). Not yet on the Jetson's own OpenCV 4.10.0 build.
- The color detection on 15 public photos of tennis balls from Wikimedia Commons (unlabeled,
  looked at by eye: a ball in 8, every circle on a ball, no false alarms), and on drawn balls of
  every size and drawn things that are not balls (`balltest`).
- `ballcheck` counting found, missed and false detections, `--write-labels`, `--res`, and the
  HEIC import.
