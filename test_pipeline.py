"""Run make_target_image on every image in a folder.

Usage: python test_pipeline.py [folder] [--scratches]   (default: samples/)
Writes before/after pairs to <folder>/out/:
  <name>_before.jpg  the original photo (orientation fixed)
  <name>_after.jpg   the target preview
  <name>_after.txt   the caption
  <name>_boxes.jpg   Gemini's boxes and labels on the original (thick = Gemini's
                     box, thin = padded region the fix works in)
"""

import argparse
import os
import time

from PIL import Image

import refurb
from pipeline import load_image
from refurb import RefurbError, make_target_image_with_info, save_debug_boxes

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DELAY_BETWEEN_IMAGES = 15  # seconds; keeps Gemini calls under the free-tier 5/minute
MAX_BEFORE_WIDTH = 1600


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default=DEFAULT_DIR, help="folder of images")
    parser.add_argument("--scratches", action="store_true", help="enable fine-scratch reduction")
    args = parser.parse_args()
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        parser.error(f"not a folder: {folder}")

    out_dir = os.path.join(folder, "out")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in EXTENSIONS
        and os.path.isfile(os.path.join(folder, f))
    )
    if not files:
        print(f"No images found in {folder}")
        return

    # Only the Gemini analysis is rate limited; skip the wait without a key.
    delay = DELAY_BETWEEN_IMAGES if refurb.GEMINI_API_KEY else 0
    processing = 0.0
    wall_start = time.perf_counter()
    done = 0
    for n, name in enumerate(files):
        if n and delay:
            print(f"(waiting {delay}s for the rate limit)")
            time.sleep(delay)

        src = os.path.join(folder, name)
        stem = os.path.join(out_dir, os.path.splitext(name)[0])
        start = time.perf_counter()
        try:
            output_path, caption, info = make_target_image_with_info(
                src, stem + "_after.jpg", scratch_reduction=args.scratches
            )
        except RefurbError as exc:
            output_path, error = None, f"FAILED ({exc})"
        except Exception as exc:
            output_path, error = None, f"FAILED (unexpected {type(exc).__name__}: {exc})"
        else:
            error = None
        elapsed = time.perf_counter() - start
        processing += elapsed
        prefix = f"[{n + 1}/{len(files)}] {name}: {elapsed:.2f}s"

        if error:
            print(f"{prefix}  {error}\n")
            continue
        done += 1
        _save_before(src, stem + "_before.jpg")
        if info.get("gemini_shot_type"):
            save_debug_boxes(src, info.get("issues"), stem + "_boxes.jpg", info.get("rotation", 0))
        with open(stem + "_after.txt", "w", encoding="utf-8") as f:
            f.write(caption + "\n")
        print(f"{prefix} -> {output_path or '(no image: not a car)'}")
        print(f"    gemini={info.get('gemini_shot_type') or 'unavailable'} "
              f"ground={info.get('ground_side') or '-'} rotation={info.get('rotation', 0)} "
              f"pipeline={info.get('pipeline_shot_type', '-')} "
              f"mask: largest={info.get('mask_largest_frac', 0):.0%} "
              f"solidity={info.get('mask_solidity', 0):.2f}"
              f"{' (studio skipped: ' + info['studio_skipped'] + ')' if info.get('studio_skipped') else ''} "
              f"scratches_filled={info.get('scratches_filled', 0)}")
        for n, (issue, fix) in enumerate(zip(info.get("issues", []), info.get("fixes", [])), 1):
            print(f"    fix {n}: {issue['type']} {issue['box_2d']} -> {fix['result']}")
        print("    " + caption.replace("\n", "\n    ") + "\n")

    wall = time.perf_counter() - wall_start
    print(f"Succeeded {done}/{len(files)}. Processing time {processing:.2f}s "
          f"(avg {processing / len(files):.2f}s/image), wall time {wall:.2f}s "
          f"including rate-limit waits.")


def _save_before(src, dst):
    img = load_image(src)
    if img.width > MAX_BEFORE_WIDTH:
        img = img.resize((MAX_BEFORE_WIDTH, round(img.height * MAX_BEFORE_WIDTH / img.width)),
                         Image.LANCZOS)
    img.save(dst, "JPEG", quality=92)


if __name__ == "__main__":
    main()
