#!/usr/bin/env python3
"""Turns a folder of labelled photos into an Ultralytics dataset, and keeps some back.

    prepare_dataset.py PHOTOS DATASET HELD_OUT [--val 0.2]

PHOTOS    photos (jpg/png) with a label file next to each: photo.jpg and photo.txt, one line
          "0 x y width height" per ball (fractions of the photo, the YOLO format), an empty
          file for a photo without a ball. Photos without a .txt are left out.
DATASET   written here: images/train, images/val, labels/train, labels/val and balls.yaml
HELD_OUT  the validation photos are also copied here, side by side with their labels, for
          `ballcheck`

The photos themselves are only read. DATASET and HELD_OUT are emptied and rewritten when they
were made by this script before; any other folder that is not empty is refused, and so is one
that is, or is inside, or holds PHOTOS.

Which photos are held out depends only on the file name, so running it again after adding
photos keeps the held-out ones held out. Needs only Python 3.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MARKER = ".made-by-prepare_dataset"


def overlaps(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


def reusable(folder: Path, photos: Path) -> str:
    """"" if the folder may be (re)written, else why not"""
    if overlaps(folder, photos):
        return f"{folder} is, is inside, or holds the photos folder {photos}"
    if folder.exists() and any(folder.iterdir()) and not (folder / MARKER).exists():
        return f"{folder} exists, is not empty and was not made by this script"
    return ""


def is_validation(name: str, share: float) -> bool:
    # a stable pick from the name: the same photo is always on the same side
    digest = hashlib.sha1(name.encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < share


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("held_out", type=Path)
    parser.add_argument("--val", type=float, default=0.2, help="share of the photos held back (default 0.2)")
    args = parser.parse_args()

    if not args.photos.is_dir():
        print(f"{args.photos} is not a folder", file=sys.stderr)
        return 1

    for folder in (args.dataset, args.held_out):
        problem = reusable(folder, args.photos)
        if problem:
            print(problem, file=sys.stderr)
            return 1

    labelled, unlabelled = [], 0
    for image in sorted(args.photos.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if image.with_suffix(".txt").is_file():
            labelled.append(image)
        else:
            unlabelled += 1
    if unlabelled:
        print(f"{unlabelled} photo(s) without a .txt are left out")
    if len(labelled) < 10:
        print(f"only {len(labelled)} labelled photo(s): at least some tens are needed, hundreds are better", file=sys.stderr)
        return 1

    train = [p for p in labelled if not is_validation(p.name, args.val)]
    val = [p for p in labelled if is_validation(p.name, args.val)]
    if not val or not train:
        # tiny sets: hold back every fifth instead of relying on the hash
        val = labelled[::5]
        train = [p for p in labelled if p not in val]

    for folder in (args.dataset, args.held_out):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        (folder / MARKER).touch()
    for split, photos in (("train", train), ("val", val)):
        (args.dataset / "images" / split).mkdir(parents=True)
        (args.dataset / "labels" / split).mkdir(parents=True)
        for image in photos:
            shutil.copy2(image, args.dataset / "images" / split / image.name)
            shutil.copy2(image.with_suffix(".txt"), args.dataset / "labels" / split / (image.stem + ".txt"))
    for image in val:
        shutil.copy2(image, args.held_out / image.name)
        shutil.copy2(image.with_suffix(".txt"), args.held_out / (image.stem + ".txt"))

    (args.dataset / "balls.yaml").write_text(
        f"path: {args.dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n"
    )

    def with_ball(photos):
        return sum(1 for p in photos if p.with_suffix(".txt").read_text().strip())

    print(f"{len(train)} photo(s) to train on ({with_ball(train)} with a ball), "
          f"{len(val)} held back ({with_ball(val)} with a ball)")
    print(f"dataset: {args.dataset}, held-out photos for ballcheck: {args.held_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
