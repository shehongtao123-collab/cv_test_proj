#!/usr/bin/env python3
"""Run test_cv over a folder and compare returned boxes with LabelMe ground truth."""

import argparse
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests


DEFAULT_URL = "http://192.168.40.31:8765/test_cv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Detection:
    points: list[tuple[float, float]]
    score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"points": self.points, "score": self.score}


def is_point(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in value)
    )


def find_detections(value: Any) -> list[Detection]:
    """Recursively find objects that contain four corner coordinates."""
    detections: list[Detection] = []
    if isinstance(value, dict):
        points = value.get("points")
        score = value.get("score")
        if isinstance(points, list) and len(points) == 4 and all(is_point(point) for point in points):
            numeric_score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
            detections.append(Detection([(float(x), float(y)) for x, y in points], numeric_score))
        for key, child in value.items():
            if key != "points":
                detections.extend(find_detections(child))
    elif isinstance(value, list):
        for child in value:
            detections.extend(find_detections(child))
    return detections


def iou(first: Detection, second: Detection) -> float:
    """Calculate IoU of two four-corner boxes using their enclosing rectangles."""
    first_x = [point[0] for point in first.points]
    first_y = [point[1] for point in first.points]
    second_x = [point[0] for point in second.points]
    second_y = [point[1] for point in second.points]
    ax1, ay1, ax2, ay2 = min(first_x), min(first_y), max(first_x), max(first_y)
    bx1, by1, bx2, by2 = min(second_x), min(second_y), max(second_x), max(second_y)

    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def match_detections(
    ground_truth: list[Detection], predictions: list[Detection], threshold: float
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedily make one-to-one matches, starting from the highest IoU."""
    candidates = sorted(
        ((iou(gt, prediction), gt_index, prediction_index)
         for gt_index, gt in enumerate(ground_truth)
         for prediction_index, prediction in enumerate(predictions)),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_predictions: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for overlap, gt_index, prediction_index in candidates:
        # A match must be strictly greater than the configured threshold.
        if overlap <= threshold:
            break
        if gt_index not in used_gt and prediction_index not in used_predictions:
            used_gt.add(gt_index)
            used_predictions.add(prediction_index)
            matches.append((gt_index, prediction_index, overlap))

    missing = [index for index in range(len(ground_truth)) if index not in used_gt]
    false_positives = [index for index in range(len(predictions)) if index not in used_predictions]
    return matches, missing, false_positives


def draw_result(
    source: Path, output: Path, ground_truth: list[Detection], predictions: list[Detection]
) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required. Install dependencies with: pip install -r requirements.txt") from exc

    shutil.copy2(source, output)
    with Image.open(output) as image:
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        for detection in ground_truth:
            draw.line(detection.points + [detection.points[0]], fill=(0, 200, 0), width=2)
        for detection in predictions:
            draw.line(detection.points + [detection.points[0]], fill=(255, 0, 0), width=2)
        image.save(output)


def request_cv(image_path: Path, url: str, timeout: float) -> Any:
    with image_path.open("rb") as image_file:
        response = requests.post(
            url,
            files={"file": (image_path.name, image_file)},
            timeout=timeout,
        )
    response.raise_for_status()
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError(f"{image_path.name}: API response is not JSON.") from exc


def create_timestamped_output_dir(output_root: Path) -> Path:
    """Create a unique timestamp-named subfolder in the chosen output root."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / timestamp
    suffix = 1
    while output_dir.exists():
        output_dir = output_root / f"{timestamp}_{suffix:02d}"
        suffix += 1
    output_dir.mkdir()
    return output_dir


def process_image(image_path: Path, output_dir: Path, url: str, timeout: float, iou_threshold: float) -> None:
    gt_path = image_path.with_suffix(".json")
    if not gt_path.is_file():
        print(f"Skipping {image_path.name}: ground-truth JSON not found: {gt_path.name}")
        return

    with gt_path.open(encoding="utf-8") as file:
        ground_truth = find_detections(json.load(file))

    cv_response = request_cv(image_path, url, timeout)
    cv_path = output_dir / f"{image_path.stem}_cv.json"
    with cv_path.open("w", encoding="utf-8") as file:
        json.dump(cv_response, file, ensure_ascii=False, indent=2)

    all_predictions = find_detections(cv_response)
    predictions = [detection for detection in all_predictions if detection.score is None or detection.score > 0.3]
    matches, missing, false_positives = match_detections(ground_truth, predictions, iou_threshold)
    true_positives = len(matches)
    false_positive_count = len(false_positives)
    false_negative_count = len(missing)
    detection_rate = true_positives / len(ground_truth) if ground_truth else 0.0
    false_positive_rate = (
        false_positive_count / len(predictions) if predictions else 0.0
    )
    miss_rate = false_negative_count / len(ground_truth) if ground_truth else 0.0

    result_path = output_dir / f"{image_path.stem}_result.jpg"
    draw_result(image_path, result_path, ground_truth, predictions)
    result = {
        "image": image_path.name,
        "ground_truth_json": gt_path.name,
        "cv_json": cv_path.name,
        "iou_threshold": iou_threshold,
        "score_filter": "CV detections with score <= 0.3 are ignored",
        "counts": {
            "ground_truth": len(ground_truth),
            "cv_before_score_filter": len(all_predictions),
            "cv_after_score_filter": len(predictions),
            "matches": len(matches),
            "false_positives": false_positive_count,
            "false_negatives": false_negative_count,
        },
        "rates": {
            "detection_rate": round(detection_rate, 6),
            "false_positive_rate": round(false_positive_rate, 6),
            "miss_rate": round(miss_rate, 6),
            "definitions": {
                "detection_rate": "matches / ground_truth",
                "false_positive_rate": "false_positives / cv_after_score_filter",
                "miss_rate": "false_negatives / ground_truth",
            },
        },
        "matches": [
            {
                "ground_truth_index": gt_index,
                "cv_index": prediction_index,
                "iou": round(overlap, 6),
                "ground_truth": ground_truth[gt_index].as_dict(),
                "cv": predictions[prediction_index].as_dict(),
            }
            for gt_index, prediction_index, overlap in matches
        ],
        "false_positives": [
            {"cv_index": index, "cv": predictions[index].as_dict()} for index in false_positives
        ],
        "false_negatives": [
            {"ground_truth_index": index, "ground_truth": ground_truth[index].as_dict()} for index in missing
        ],
    }
    with (output_dir / f"{image_path.stem}_result.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(
        f"{image_path.name}: matches={len(matches)}, "
        f"false_positives={false_positive_count}, false_negatives={false_negative_count}, "
        f"detection_rate={detection_rate:.2%}, false_positive_rate={false_positive_rate:.2%}, "
        f"miss_rate={miss_rate:.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare test_cv results with same-name LabelMe JSON annotations.")
    parser.add_argument("input_dir", type=Path, help="Folder containing images and same-name ground-truth JSON files")
    parser.add_argument("output_dir", type=Path, help="Output root; a date-time subfolder is created inside it")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API URL (default: {DEFAULT_URL})")
    parser.add_argument("--timeout", type=float, default=60, help="Request timeout in seconds (default: 60)")
    parser.add_argument("--iou-threshold", type=float, default=0.33, help="IoU must exceed this value to match (default: 0.33)")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    if not 0 <= args.iou_threshold <= 1:
        parser.error("--iou-threshold must be between 0 and 1")
    output_dir = create_timestamped_output_dir(args.output_dir)
    print(f"Output directory: {output_dir}")

    images = sorted(path for path in args.input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        parser.error("No supported image files were found in the input folder")
    for image_path in images:
        process_image(image_path, output_dir, args.url, args.timeout, args.iou_threshold)


if __name__ == "__main__":
    main()
