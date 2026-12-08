#!/usr/bin/env bash
# Makes the photos in a folder usable: converts the HEIC ones (iPhone) to JPEG next to them.
# The tools read jpg, png and bmp, not HEIC. Run from the code folder:
#
#   tools/ball-training/import_photos.sh [FOLDER]      (default res/balls)
#
# The HEIC files stay, new .jpg files appear beside them (see convert_photos.py). Label the .jpg
# files. Needs Python 3 and internet (once, for Pillow and pillow-heif in the training
# environment ball-training-work/venv, which nothing else on the computer sees).
set -euo pipefail

FOLDER="${1:-res/balls}"
WORK="${WORK:-./ball-training-work}"
if [ ! -d "$FOLDER" ]; then
    echo "$FOLDER is not a folder (run from the code folder)" >&2
    exit 1
fi

mkdir -p "$WORK"
if [ ! -x "$WORK/venv/bin/python" ]; then
    python3 -m venv "$WORK/venv"
fi
"$WORK/venv/bin/python" -c "import PIL, pillow_heif" 2>/dev/null || "$WORK/venv/bin/pip" install --quiet pillow pillow-heif
"$WORK/venv/bin/python" "$(cd "$(dirname "$0")" && pwd)/convert_photos.py" "$FOLDER"
