#!/usr/bin/env bash
# Trains the tennis ball model on photos of your ball and puts it where the app finds it.
# Runs on the computer you train on (not the robot); needs Python 3 and internet (for the
# Ultralytics package and the pretrained starting weights, once).
#
#   tools/ball-training/train.sh [PHOTOS]
#
# PHOTOS  folder of photos with labels next to them (photo.jpg + photo.txt, YOLO format; an
#         empty .txt for a photo without a ball), default res/balls. Only read, never changed.
#         See docs/ball-model.md
#
# Run it from the code folder. It
#   1. splits the photos: most to train on, a fifth held back (copied to
#      ball-training-work/held-out, for ballcheck)
#   2. trains a small YOLO model (YOLOv8n) starting from the stock one
#   3. exports it to ONNX and copies it to res/ball_detector.onnx
# Settings through the environment: EPOCHS (default 100), IMGSZ (640), DEVICE (default: the
# GPU if there is one), WORK (where the dataset and the training runs go, default ./ball-training-work).
set -euo pipefail

if [ $# -gt 1 ] || [ ! -d "${1:-res/balls}" ]; then
    echo "usage: tools/ball-training/train.sh [PHOTOS]   (a folder of photos with .txt labels, default res/balls)" >&2
    exit 1
fi
if [ ! -d res ] || [ ! -d tools/ball-training ]; then
    echo "run this from the code folder" >&2
    exit 1
fi

PHOTOS="${1:-res/balls}"
EPOCHS="${EPOCHS:-100}"
IMGSZ="${IMGSZ:-640}"
WORK="${WORK:-./ball-training-work}"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$WORK"
python3 "$HERE/prepare_dataset.py" "$PHOTOS" "$WORK/dataset" "$WORK/held-out"

# the training tools go into their own environment, nothing is installed on the system
if [ ! -x "$WORK/venv/bin/yolo" ]; then
    echo "setting up the training environment (once, a few minutes)"
    [ -d "$WORK/venv" ] || python3 -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" install --quiet ultralytics onnx onnxslim onnxruntime
fi

DEVICE_ARG=()
if [ -n "${DEVICE:-}" ]; then DEVICE_ARG=("device=$DEVICE"); fi

# the pretrained weights are downloaded into the work folder on the first run
cd "$WORK"
RUN="ball-$(date +%Y%m%d-%H%M%S)"
./venv/bin/yolo detect train data=dataset/balls.yaml model=yolov8n.pt imgsz="$IMGSZ" epochs="$EPOCHS" \
    patience=30 project=runs name="$RUN" ${DEVICE_ARG[@]+"${DEVICE_ARG[@]}"}
# where Ultralytics puts the run differs between versions (runs/detect/runs/NAME, runs/NAME), so
# the weights it just wrote are looked for instead of guessed
BEST="$(find runs -type f -path "*/$RUN/weights/best.pt" | head -n 1)"
if [ -z "$BEST" ]; then
    echo "the training finished but no best.pt for $RUN was found under $WORK/runs" >&2
    exit 1
fi
./venv/bin/yolo export model="$BEST" format=onnx imgsz="$IMGSZ" opset=12 simplify=True
ONNX="$(cd "$(dirname "$BEST")" && pwd)/best.onnx"
cd - > /dev/null

if [ ! -f "$ONNX" ]; then
    echo "the export did not produce $ONNX" >&2
    exit 1
fi
cp "$ONNX" res/ball_detector.onnx
echo
echo "the model is in res/ball_detector.onnx. Next:"
echo "  ./build-tools/ballcheck $WORK/held-out --color --out ./checked-color   # before: the color detection"
echo "  ./build-tools/ballcheck $WORK/held-out --out ./checked-model           # after: the new model"
echo "and copy res/ball_detector.onnx to the robot's code/res/ folder (docs/ball-model.md)."
