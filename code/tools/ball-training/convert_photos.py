#!/usr/bin/env python3
"""Turns the HEIC photos in a folder (iPhone photos) into JPEGs next to them.

    convert_photos.py FOLDER [--max-side 1920]

For every .heic/.heif in FOLDER (not in folders inside it) a .jpg of the same name is written
next to it, unless there is one already. The picture is made upright first (the rotation a phone
only notes in the file is applied to the pixels, and the note is dropped), so a labeling tool,
ballcheck and the training all agree on which way is up. A longer side than --max-side is
scaled down. The HEIC files are not changed.

Needs Pillow and pillow-heif (import_photos.sh sets them up).
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-side", type=int, default=1920)
    args = parser.parse_args()
    if not args.folder.is_dir():
        print(f"{args.folder} is not a folder", file=sys.stderr)
        return 1

    converted = skipped = failed = 0
    for source in sorted(args.folder.iterdir()):
        if source.suffix.lower() not in (".heic", ".heif"):
            continue
        target = source.with_suffix(".jpg")
        if target.exists():
            skipped += 1
            continue
        try:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            if max(image.size) > args.max_side:
                image.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
            image.save(target, "JPEG", quality=92)
            converted += 1
            print(f"{source.name} -> {target.name} ({image.width}x{image.height})")
        except Exception as error:  # a damaged file must not stop the others
            failed += 1
            print(f"{source.name}: {error}", file=sys.stderr)
    print(f"{converted} converted, {skipped} already had a .jpg, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
