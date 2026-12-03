"""
Dataset Preparation Utility for CDA 4125 Parallel Image Processing
==================================================================

What this script does:
    Converts standard color or grayscale images (.jpg, .png, .webp, etc.) into
    standardized 8-bit single-channel grayscale PGM (P5) files at the two
    benchmark resolutions required by the project spec: 512x512 and 1024x1024.

Why PGM format?
    Binary PGM ('P5') stores raw 1-byte-per-pixel brightness values (0-255)
    after a 3-line ASCII header. Our C/CUDA harness loads these buffers
    directly into RAM without needing external C image libraries.

How to run (from the repository root):
    1. Prepare both standard benchmark classes (portrait & landscape):
       python scripts/prepare_datasets.py --portrait data/portrait.jpg --landscape data/landscape.jpg

    2. Prepare a single image on the fly (e.g., for the live class defense):
       python scripts/prepare_datasets.py --extra path/to/new_image.png demo

Outputs created in data/ (by default):
    - <label>_512.pgm   (0.26 MP — tests thread launch & transfer overhead)
    - <label>_1024.pgm  (1.05 MP — tests cache limits & GPU throughput)

Dependencies:
    pip install pillow
"""

import argparse
from pathlib import Path
from PIL import Image, ImageOps

# Fixed square resolutions mandated by Section 4 of the project specification
RESOLUTIONS = (512, 1024)


def process_image(input_path: Path, label: str, out_dir: Path) -> None:
    """
    Convert a source image to 8-bit grayscale, center-crop it to a square,
    and export resized .pgm files for every resolution in RESOLUTIONS.

    Args:
        input_path: Path to the source image file (.jpg, .png, etc.).
        label: Prefix used for output filenames (e.g., 'portrait' -> 'portrait_512.pgm').
        out_dir: Directory where the generated .pgm files will be saved.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as img:
        # 'L' mode converts RGB/RGBA images into 1-channel 8-bit grayscale (0-255)
        gray = img.convert("L")

        for size in RESOLUTIONS:
            # Center-crop (0.5, 0.5) to a 1:1 square before resizing so rectangular
            # photos are never stretched or distorted, using Lanczos filtering.
            squared = ImageOps.fit(
                gray,
                (size, size),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            dest = out_dir / f"{label}_{size}.pgm"
            squared.save(dest)
            print(f"[OK] Saved {dest} ({size}x{size}, 8-bit grayscale PGM)")


def main() -> None:
    """Parse CLI arguments and generate standardized PGM datasets."""
    parser = argparse.ArgumentParser(
        description="Center-crop and convert test images to 512x512 and 1024x1024 grayscale PGM files."
    )
    parser.add_argument(
        "--portrait",
        type=Path,
        help="Path to the portrait source image (saves portrait_512.pgm and portrait_1024.pgm)",
    )
    parser.add_argument(
        "--landscape",
        type=Path,
        help="Path to the landscape source image (saves landscape_512.pgm and landscape_1024.pgm)",
    )
    parser.add_argument(
        "--extra",
        nargs=2,
        metavar=("IMAGE_PATH", "LABEL"),
        help="Convert an arbitrary image with a custom output prefix (useful for live defense demos)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Destination folder for generated .pgm files (default: data/)",
    )

    args = parser.parse_args()

    if not any([args.portrait, args.landscape, args.extra]):
        parser.error("Provide at least one of --portrait, --landscape, or --extra.")

    if args.portrait:
        process_image(args.portrait, "portrait", args.out_dir)

    if args.landscape:
        process_image(args.landscape, "landscape", args.out_dir)

    if args.extra:
        img_path, label = Path(args.extra[0]), args.extra[1]
        process_image(img_path, label, args.out_dir)


if __name__ == "__main__":
    main()