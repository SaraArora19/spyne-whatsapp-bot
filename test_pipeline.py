import os
import time

from pipeline import process_image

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
    for name in files:
        src = os.path.join(SAMPLES_DIR, name)
        dst = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".jpg")
        start = time.perf_counter()
        try:
            process_image(src, dst)
        except Exception as exc:
            print(f"{name}: FAILED ({exc})")
            continue
        elapsed = time.perf_counter() - start
        total += elapsed
        print(f"{name}: {elapsed:.2f}s -> {dst}")

    print(f"Processed {len(files)} image(s) in {total:.2f}s")


if __name__ == "__main__":
    main()
