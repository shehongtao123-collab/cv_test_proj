#!/usr/bin/env python3
"""Upload an image to test_cv and save a copy with returned boxes drawn on it."""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import requests


DEFAULT_URL = "http://192.168.40.31:8765/test_cv"


def is_point(value: Any) -> bool:
    """Return whether value is a two-number pixel coordinate."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in value)
    )


def find_rectangles(value: Any) -> list[tuple[list[tuple[float, float]], float | None]]:
    """Find every JSON object that has a four-corner ``points`` field."""
    rectangles: list[tuple[list[tuple[float, float]], float | None]] = []
    if isinstance(value, dict):
        points = value.get("points")
        score = value.get("score")
        should_draw = not (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and score <= 0.3
        )
        if should_draw and isinstance(points, list) and len(points) == 4 and all(is_point(point) for point in points):
            numeric_score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
            rectangles.append(([(float(x), float(y)) for x, y in points], numeric_score))
        for key, child in value.items():
            if key != "points":
                rectangles.extend(find_rectangles(child))
    elif isinstance(value, list):
        for child in value:
            rectangles.extend(find_rectangles(child))
    return rectangles


def draw_rectangles(
    image_path: Path,
    output_path: Path,
    rectangles: list[tuple[list[tuple[float, float]], float | None]],
) -> None:
    """Copy an image, then draw each returned rectangle and its score in red."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required. Install dependencies with: pip install -r requirements.txt") from exc

    shutil.copy2(image_path, output_path)
    with Image.open(output_path) as image:
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        for corners, score in rectangles:
            draw.line(corners + [corners[0]], fill=(255, 0, 0), width=2)
            if score is not None:
                label = f"{score:.3f}"
                min_x = min(point[0] for point in corners)
                max_x = max(point[0] for point in corners)
                min_y = min(point[1] for point in corners)
                max_y = max(point[1] for point in corners)
                label_box = draw.textbbox((0, 0), label)
                label_width = label_box[2] - label_box[0]
                label_height = label_box[3] - label_box[1]
                margin = 3
                clamp_x = lambda x: min(max(0, x), max(0, image.width - label_width))
                clamp_y = lambda y: min(max(0, y), max(0, image.height - label_height))

                # Prefer labels outside the box.  Test each actual text box so it
                # never crosses an image boundary.
                candidates = [
                    (clamp_x(min_x), min_y - label_height - margin),  # above
                    (clamp_x(min_x), max_y + margin),  # below
                    (max_x + margin, clamp_y(min_y)),  # right
                    (min_x - label_width - margin, clamp_y(min_y)),  # left
                ]
                x = y = 0
                for candidate_x, candidate_y in candidates:
                    left, top, right, bottom = draw.textbbox((candidate_x, candidate_y), label)
                    if left >= 0 and top >= 0 and right <= image.width and bottom <= image.height:
                        x, y = candidate_x, candidate_y
                        break
                else:
                    # A box may occupy the whole image; retain a visible label in
                    # that exceptional case by clamping it to the image edge.
                    x = clamp_x(min_x)
                    y = clamp_y(min_y)

                left, top, right, bottom = draw.textbbox((x, y), label)
                draw.rectangle((left, top, right, bottom), fill=(255, 255, 255))
                draw.text((x, y), label, fill=(255, 0, 0))
        image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Call the test_cv image-upload API")
    parser.add_argument("image", type=Path, help="Path to the image to upload")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API URL (default: {DEFAULT_URL})")
    parser.add_argument("--timeout", type=float, default=60, help="Request timeout in seconds (default: 60)")
    parser.add_argument("--output", type=Path, help="Marked image path (default: <image>_marked<suffix>)")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file does not exist: {args.image}")

    with args.image.open("rb") as image_file:
        response = requests.post(
            args.url,
            files={"file": (args.image.name, image_file)},
            timeout=args.timeout,
        )

    print(f"HTTP {response.status_code}")
    try:
        result = response.json()
    except ValueError:
        print(response.text)
        response.raise_for_status()
        raise RuntimeError("The API returned non-JSON content; no image was created.")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    response.raise_for_status()

    rectangles = find_rectangles(result)
    if not rectangles:
        raise RuntimeError("No object with four point coordinates was found in the JSON response.")

    default_output = args.image.with_name(f"{args.image.stem}_marked{args.image.suffix}")
    output_path = args.output or default_output
    draw_rectangles(args.image, output_path, rectangles)
    print(f"Drew {len(rectangles)} rectangle(s): {output_path}")


if __name__ == "__main__":
    main()
