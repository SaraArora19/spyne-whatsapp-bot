"""Run make_target_image on every image in a folder.

Usage: python test_pipeline.py [folder]   (default: samples/)
Results go to <folder>/out/.
"""

import argparse
import os
import time

from refurb import RefurbError, make_target_image

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DELAY_BETWEEN_IMAGES = 15  # seconds; keeps us under the free-tier 5 requests/minute


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default=DEFAULT_DIR, help="folder of images")
    folder = os.path.abspath(parser.parse_args().folder)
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

    processing = 0.0  # time spent on images, successes and failures alike
    wall_start = time.perf_counter()
    done = 0
    for n, name in enumerate(files):
        if n:
            print(f"(waiting {DELAY_BETWEEN_IMAGES}s for the rate limit)")
            time.sleep(DELAY_BETWEEN_IMAGES)

        src = os.path.join(folder, name)
        dst = os.path.join(out_dir, os.path.splitext(name)[0] + "_target.jpg")
        start = time.perf_counter()
        try:
            output_path, caption = make_target_image(src, dst)
        except RefurbError as exc:
            result = f"FAILED ({exc})"
        except Exception as exc:
            result = f"FAILED (unexpected {type(exc).__name__}: {exc})"
        else:
            done += 1
            result = None
        elapsed = time.perf_counter() - start
        processing += elapsed

        if result:
            print(f"[{n + 1}/{len(files)}] {name}: {elapsed:.2f}s  {result}\n")
            continue
        # Keep the caption next to the image for review.
        with open(os.path.splitext(dst)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(caption + "\n")
        print(f"[{n + 1}/{len(files)}] {name}: {elapsed:.2f}s -> "
              f"{output_path or '(no image: not a car)'}")
        print("    " + caption.replace("\n", "\n    ") + "\n")

    wall = time.perf_counter() - wall_start
    print(f"Succeeded {done}/{len(files)}. Processing time {processing:.2f}s "
          f"(avg {processing / len(files):.2f}s/image), wall time {wall:.2f}s "
          f"including rate-limit waits.")


if __name__ == "__main__":
    main()
