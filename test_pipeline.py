import os
import time

from refurb import RefurbError, make_target_image

SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
OUT_DIR = os.path.join(SAMPLES_DIR, "out")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(
        f
        for f in os.listdir(SAMPLES_DIR)
        if os.path.splitext(f)[1].lower() in EXTENSIONS
    )
    if not files:
        print(f"No images found in {SAMPLES_DIR}")
        return

    total = 0.0
    done = 0
    for name in files:
        src = os.path.join(SAMPLES_DIR, name)
        dst = os.path.join(OUT_DIR, os.path.splitext(name)[0] + "_target.jpg")
        start = time.perf_counter()
        try:
            output_path, caption = make_target_image(src, dst)
        except RefurbError as exc:
            print(f"{name}: FAILED ({exc})\n")
            continue
        except Exception as exc:
            print(f"{name}: FAILED (unexpected {type(exc).__name__}: {exc})\n")
            continue
        elapsed = time.perf_counter() - start
        total += elapsed
        done += 1

        # Keep the caption next to the image for review.
        with open(os.path.splitext(dst)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(caption + "\n")
        print(f"{name}: {elapsed:.2f}s -> {output_path or '(no image: not a car)'}")
        print("    " + caption.replace("\n", "\n    ") + "\n")

    print(f"Processed {done}/{len(files)} image(s) in {total:.2f}s")


if __name__ == "__main__":
    main()
