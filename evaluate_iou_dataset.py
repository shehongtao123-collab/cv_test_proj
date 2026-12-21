#!/usr/bin/env python3
"""启动命令：python3 evaluate_iou_dataset.py --config evaluation_datasets.json --output-root outputs"""

import argparse
import html
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Any
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    label: str | None = None
    score: float | None = None


def number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def box_from_points(points: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(points, list) or len(points) < 2:
        return None
    pairs = [(number(point[0]), number(point[1])) for point in points if isinstance(point, list) and len(point) == 2]
    if len(pairs) != len(points) or any(x is None or y is None for x, y in pairs):
        return None
    xs = [x for x, _ in pairs if x is not None]
    ys = [y for _, y in pairs if y is not None]
    return min(xs), min(ys), max(xs), max(ys)


def load_gt(path: Path) -> list[Detection]:
    data = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for shape in data.get("shapes", []):
        if isinstance(shape, dict) and (box := box_from_points(shape.get("points"))):
            result.append(Detection(box, shape.get("label") if isinstance(shape.get("label"), str) else None))
    return result


def load_predictions(path: Path) -> list[Detection]:
    result: list[Detection] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            raw = value.get("bbox_xyxy", value.get("xyxy"))
            box = None
            if isinstance(raw, list) and len(raw) == 4 and all(number(item) is not None for item in raw):
                x1, y1, x2, y2 = [number(item) for item in raw]
                box = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
            else:
                box = box_from_points(value.get("points"))
            if box:
                result.append(Detection(box, value.get("label") if isinstance(value.get("label"), str) else None, number(value.get("score"))))
                return
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(json.loads(path.read_text(encoding="utf-8")))
    return result


def iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union else 0.0


def match(gt: list[Detection], pred: list[Detection], threshold: float) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """One-to-one IoU matching. Labels must be identical to match."""
    candidates = sorted(((iou(g, p), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred)), reverse=True)
    used_gt, used_pred, matches = set(), set(), []
    for overlap, gi, pi in candidates:
        if overlap <= threshold:
            break
        if gt[gi].label != pred[pi].label:  # Prevent cross-class matches.
            continue
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi); used_pred.add(pi); matches.append((gi, pi, overlap))
    return matches, [i for i in range(len(gt)) if i not in used_gt], [i for i in range(len(pred)) if i not in used_pred]


def area(detection: Detection) -> float:
    x1, y1, x2, y2 = detection.box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def nested_coverage(first: Detection, second: Detection) -> float:
    """Return the proportion of the smaller box covered by the larger box."""
    ax1, ay1, ax2, ay2 = first.box
    bx1, by1, bx2, by2 = second.box
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    smaller_area = min(area(first), area(second))
    return intersection / smaller_area if smaller_area else 0.0


def prediction_coverage_by_gt(prediction: Detection, ground_truth: Detection) -> float:
    """Return the percentage of a prediction box that lies inside a GT box."""
    ax1, ay1, ax2, ay2 = prediction.box
    bx1, by1, bx2, by2 = ground_truth.box
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return intersection / area(prediction) if area(prediction) else 0.0


def suppress_nested_false_positives(
    predictions: list[Detection], matches: list[tuple[int, int, float]], false_positive_indices: list[int], threshold: float
) -> tuple[list[int], list[int]]:
    """Exclude false positives linked by nested-box chains to a matched prediction."""
    matched_prediction_indices = {prediction_index for _, prediction_index, _ in matches}
    neighbours: dict[int, set[int]] = {index: set() for index in range(len(predictions))}
    for left in range(len(predictions)):
        for right in range(left + 1, len(predictions)):
            if (
                predictions[left].label == predictions[right].label
                and area(predictions[left]) != area(predictions[right])
                and nested_coverage(predictions[left], predictions[right]) >= threshold
            ):
                neighbours[left].add(right)
                neighbours[right].add(left)

    connected_to_match = set(matched_prediction_indices)
    pending = list(matched_prediction_indices)
    while pending:
        current = pending.pop()
        for neighbour in neighbours[current]:
            if neighbour not in connected_to_match:
                connected_to_match.add(neighbour)
                pending.append(neighbour)

    suppressed: list[int] = []
    remaining: list[int] = []
    for index in false_positive_indices:
        (suppressed if index in connected_to_match else remaining).append(index)
    return remaining, suppressed


def suppress_split_false_positives(
    ground_truth: list[Detection], predictions: list[Detection], matches: list[tuple[int, int, float]],
    false_positive_indices: list[int], threshold: float
) -> tuple[list[int], list[int]]:
    """Exclude unmatched same-label pieces mostly contained by a matched GT box."""
    matched_gt_indices = {gt_index for gt_index, _, _ in matches}
    suppressed: list[int] = []
    remaining: list[int] = []
    for prediction_index in false_positive_indices:
        prediction = predictions[prediction_index]
        is_split_piece = any(
            prediction.label == ground_truth[gt_index].label
            and prediction_coverage_by_gt(prediction, ground_truth[gt_index]) >= threshold
            for gt_index in matched_gt_indices
        )
        (suppressed if is_split_piece else remaining).append(prediction_index)
    return remaining, suppressed


def find_prediction_dir(path: Path) -> Path:
    return path if any(path.glob("*.json")) else (path / "infer" if (path / "infer").is_dir() else path)


def find_image(gt_dir: Path, stem: str) -> Path | None:
    return next((gt_dir / f"{stem}{suffix}" for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp") if (gt_dir / f"{stem}{suffix}").is_file()), None)


def draw_overlay(source: Path, output: Path, gt: list[Detection], valid: list[Detection], ignored: list[Detection]) -> None:
    with Image.open(source) as original:
        image = original.convert("RGB"); draw = ImageDraw.Draw(image)
        for kind, detections, color in (("GT", gt, (24, 134, 75)), ("Pred", valid, (203, 59, 55)), ("Ignored", ignored, (182, 106, 0))):
            for index, detection in enumerate(detections, 1):
                coords = tuple(round(value) for value in detection.box)
                draw.rectangle(coords, outline=color, width=4)
                score = "" if detection.score is None else f" {detection.score:.3f}"
                draw.text((coords[0] + 4, max(0, coords[1] - 18)), f"{kind}-{index}{score}", fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
        image.save(output, quality=95)


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def business_label_name(label: str) -> str:
    return {"hair": "毛发", "stains": "污渍"}.get(label, label)


def image_level_business_metrics(images: list[dict[str, Any]], labels: list[str]) -> dict[str, dict[str, Any]]:
    """Compute per-label image-level TP/FN/FP/TN, independent of box IoU."""
    results: dict[str, dict[str, Any]] = {}
    for label in labels:
        counts = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
        for image in images:
            actual_positive = label in image["gt_labels"]
            predicted_positive = label in image["predicted_labels"]
            if actual_positive and predicted_positive:
                counts["TP"] += 1
            elif actual_positive:
                counts["FN"] += 1
            elif predicted_positive:
                counts["FP"] += 1
            else:
                counts["TN"] += 1
        results[label] = {
            "counts": counts,
            "metrics": {
                "recall": rate(counts["TP"], counts["TP"] + counts["FN"]),
                "miss_rate": rate(counts["FN"], counts["TP"] + counts["FN"]),
                "false_positive_rate": rate(counts["FP"], counts["FP"] + counts["TN"]),
            },
        }
    return results


def business_metric_rows(metrics_by_label: dict[str, dict[str, Any]]) -> str:
    rows = []
    for label, result in metrics_by_label.items():
        counts, metrics = result["counts"], result["metrics"]
        rows.append(
            f'<tr><td>{html.escape(business_label_name(label))}</td><td class="num">{counts["TP"]}</td>'
            f'<td class="num">{counts["FN"]}</td><td class="num">{counts["FP"]}</td>'
            f'<td class="num">{counts["TN"]}</td><td class="num">{pct(metrics["recall"])}</td>'
            f'<td class="num">{pct(metrics["miss_rate"])}</td><td class="num">{pct(metrics["false_positive_rate"])}</td></tr>'
        )
    return "\n".join(rows)


def render_dataset_report(result: dict[str, Any], output_dir: Path, title: str) -> None:
    template = Template(Path(__file__).with_name("evaluation_report_template.html").read_text(encoding="utf-8"))
    cards = []
    for item in result["images"]:
        c = item["counts"]; issue = c["false_positives"] or c["false_negatives"]
        status = '<span class="tag issue">存在误检或漏检</span>' if issue else '<span class="tag ok">全部匹配</span>'
        image = f'<img src="{html.escape(item["overlay"], quote=True)}" alt="{html.escape(item["image"])} 标注图">' if item["overlay"] else "<p>未找到原图。</p>"
        cards.append(f'<article class="detail"><h3>{html.escape(item["image"])}{status}</h3><p class="detail-summary">真值 {c["ground_truth"]}　有效预测 {c["pred_after_score_filter"]}　匹配 {c["matches"]}　误检 {c["false_positives"]}　漏检 {c["false_negatives"]}</p>{image}</article>')
    t, m = result["totals"], result["metrics"]
    values = {"report_title": title, "evaluation_time": result["evaluation_time"], "image_count": len(result["images"]), **result["paths"], "score_rule": result["rules"]["score_filter"], "iou_rule": result["rules"]["iou_match"] + " " + result["rules"]["nested_box_suppression"] + " " + result["rules"]["split_box_suppression"], "detection_rate": pct(m["detection_rate"]), "miss_rate": pct(m["miss_rate"]), "false_positive_rate": pct(m["false_positive_rate"]), "business_metric_rows": business_metric_rows(result["business_image_metrics"]), "ground_truth": t["ground_truth"], "pred_before": t["pred_before_score_filter"], "ignored": t["ignored_low_score"], "suppressed_nested": t["suppressed_nested"], "suppressed_split": t["suppressed_split"], "pred_after": t["pred_after_score_filter"], "matches": t["matches"], "false_positives": t["false_positives"], "false_negatives": t["false_negatives"], "image_cards": "\n".join(cards)}
    (output_dir / "algorithm_report.html").write_text(template.substitute({key: html.escape(str(value)) if key not in {"image_cards", "business_metric_rows"} else value for key, value in values.items()}), encoding="utf-8")


def render_business_dataset_report(result: dict[str, Any], output_dir: Path, title: str) -> None:
    template = Template(Path(__file__).with_name("business_report_template.html").read_text(encoding="utf-8"))
    values = {
        "report_title": title,
        "evaluation_time": result["evaluation_time"],
        "image_count": len(result["images"]),
        "business_metric_rows": business_metric_rows(result["business_image_metrics"]),
    }
    (output_dir / "business_report.html").write_text(template.substitute({key: html.escape(str(value)) if key != "business_metric_rows" else value for key, value in values.items()}), encoding="utf-8")


def evaluate(gt_dir: Path, pred_dir: Path, output_dir: Path, score_threshold: float, iou_threshold: float, nested_threshold: float, split_threshold: float, business_labels: list[str], name: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True); image_dir = output_dir / "images"; image_dir.mkdir()
    prediction_dir = find_prediction_dir(pred_dir); images = []
    for gt_path in sorted(gt_dir.glob("*.json")):
        pred_path = prediction_dir / gt_path.name
        gt, raw = load_gt(gt_path), load_predictions(pred_path) if pred_path.is_file() else []
        score_valid = [d for d in raw if d.score is None or d.score >= score_threshold]
        ignored_low_score = [d for d in raw if d.score is not None and d.score < score_threshold]
        matches, fn, fp_before_suppression = match(gt, score_valid, iou_threshold)
        fp_after_nested, suppressed_nested_indices = suppress_nested_false_positives(score_valid, matches, fp_before_suppression, nested_threshold)
        fp, suppressed_split_indices = suppress_split_false_positives(gt, score_valid, matches, fp_after_nested, split_threshold)
        suppressed_nested = [score_valid[index] for index in suppressed_nested_indices]
        suppressed_split = [score_valid[index] for index in suppressed_split_indices]
        suppressed_all = set(suppressed_nested_indices + suppressed_split_indices)
        valid = [item for index, item in enumerate(score_valid) if index not in suppressed_all]
        ignored = ignored_low_score + suppressed_nested + suppressed_split
        source = find_image(gt_dir, gt_path.stem); overlay = image_dir / f"{gt_path.stem}_overlay.jpg"
        if source: draw_overlay(source, overlay, gt, valid, ignored)
        images.append({"image": gt_path.stem, "overlay": str(overlay.relative_to(output_dir)) if source else None, "gt_labels": sorted({item.label for item in gt if item.label}), "predicted_labels": sorted({item.label for item in score_valid if item.label}), "counts": {"ground_truth": len(gt), "pred_before_score_filter": len(raw), "pred_after_score_filter": len(valid), "ignored_low_score": len(ignored_low_score), "suppressed_nested": len(suppressed_nested), "suppressed_split": len(suppressed_split), "matches": len(matches), "false_positives": len(fp), "false_negatives": len(fn)}, "matches": [{"gt_index": a, "pred_index": b, "iou": round(c, 6)} for a, b, c in matches]})
    keys = images[0]["counts"]
    total = {key: sum(item["counts"][key] for item in images) for key in keys}
    business_image_metrics = image_level_business_metrics(images, business_labels)
    result = {"evaluation_time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "paths": {"gt_dir": str(gt_dir), "pred_dir": str(prediction_dir)}, "rules": {"score_filter": f"Only predictions with score >= {score_threshold} are evaluated; score < {score_threshold} is ignored.", "iou_match": f"Ground-truth and prediction labels must be identical. One-to-one greedy matching is processed in descending IoU order; IoU must be strictly greater than {iou_threshold}.", "nested_box_suppression": f"For predictions with identical labels, boxes connected to a matched prediction by nested-box coverage >= {nested_threshold} are suppressed after matching.", "split_box_suppression": f"Unmatched same-label predictions with at least {split_threshold} of their area inside a matched GT box are treated as split pieces and suppressed after matching.", "business_image_level": "For each configured class, image-level TP/FN/FP/TN is based on whether GT and score-filtered predictions contain that class."}, "totals": total, "metrics": {"detection_rate": rate(total["matches"], total["ground_truth"]), "miss_rate": rate(total["false_negatives"], total["ground_truth"]), "false_positive_rate": rate(total["false_positives"], total["pred_after_score_filter"])}, "business_image_metrics": business_image_metrics, "images": images}
    (output_dir / "evaluation_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    render_dataset_report(result, output_dir, f"{name} 算法指标报告")
    render_business_dataset_report(result, output_dir, f"{name} 业务指标报告")
    return result


def make_output_dir(root: Path) -> Path:
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S"); candidate = root / stamp; suffix = 1
    while candidate.exists(): candidate = root / f"{stamp}_{suffix:02d}"; suffix += 1
    candidate.mkdir(parents=True); return candidate


def render_task(task: dict[str, Any], output_dir: Path) -> None:
    template = Template(Path(__file__).with_name("evaluation_task_report_template.html").read_text(encoding="utf-8"))
    rows = []
    for d in task["datasets"]:
        t, m = d["totals"], d["metrics"]
        rows.append(f'<tr><td>{html.escape(d["name"])}</td><td class="num">{d["image_count"]}</td><td class="num">{t["ground_truth"]}</td><td class="num">{t["pred_after_score_filter"]}</td><td class="num">{t["matches"]}</td><td class="num">{t["false_positives"]}</td><td class="num">{t["false_negatives"]}</td><td class="num">{pct(m["detection_rate"])}</td><td class="num">{pct(m["miss_rate"])}</td><td class="num">{pct(m["false_positive_rate"])}</td><td><a href="{html.escape(d["report"], quote=True)}">打开报告</a></td></tr>')
    problem_rows = []
    for case in task["problem_cases"]:
        overlay = f'<a href="{html.escape(case["overlay"], quote=True)}">查看标注图</a>' if case["overlay"] else "—"
        problem_rows.append(
            f'<tr><td>{case["priority"]}</td><td>{html.escape(case["dataset"])}</td><td>{html.escape(case["image"])}</td>'
            f'<td class="num">{case["matches"]}</td><td class="num">{case["false_positives"]}</td>'
            f'<td class="num">{case["false_negatives"]}</td><td class="num">{case["issue_count"]}</td><td>{overlay}</td></tr>'
        )
    t, m = task["totals"], task["metrics"]
    values = {"evaluation_time": task["evaluation_time"], "dataset_count": len(task["datasets"]), "detection_rate": pct(m["detection_rate"]), "miss_rate": pct(m["miss_rate"]), "false_positive_rate": pct(m["false_positive_rate"]), "business_metric_rows": business_metric_rows(task["business_image_metrics"]), "problem_case_rows": "\n".join(problem_rows), "dataset_rows": "\n".join(rows)}
    (output_dir / "algorithm_task_report.html").write_text(template.substitute({key: html.escape(str(value)) if key not in {"dataset_rows", "business_metric_rows", "problem_case_rows"} else value for key, value in values.items()}), encoding="utf-8")


def render_business_task(task: dict[str, Any], output_dir: Path) -> None:
    template = Template(Path(__file__).with_name("business_task_report_template.html").read_text(encoding="utf-8"))
    rows = []
    for dataset in task["datasets"]:
        metrics = dataset["business_image_metrics"]
        hair = metrics.get("hair", {"metrics": {"recall": None, "false_positive_rate": None}})["metrics"]
        stains = metrics.get("stains", {"metrics": {"recall": None, "false_positive_rate": None}})["metrics"]
        rows.append(
            f'<tr><td>{html.escape(dataset["name"])}</td><td class="num">{dataset["image_count"]}</td>'
            f'<td class="num">{pct(hair["recall"])}</td><td class="num">{pct(hair["false_positive_rate"])}</td>'
            f'<td class="num">{pct(stains["recall"])}</td><td class="num">{pct(stains["false_positive_rate"])}</td>'
            f'<td><a href="{html.escape(dataset["business_report"], quote=True)}">打开报告</a></td></tr>'
        )
    values = {
        "evaluation_time": task["evaluation_time"],
        "dataset_count": len(task["datasets"]),
        "business_metric_rows": business_metric_rows(task["business_image_metrics"]),
        "dataset_business_rows": "\n".join(rows),
    }
    (output_dir / "business_task_report.html").write_text(template.substitute({key: html.escape(str(value)) if key not in {"business_metric_rows", "dataset_business_rows"} else value for key, value in values.items()}), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True); parser.add_argument("--output-root", type=Path, default=Path("outputs")); args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")); entries = config.get("datasets", [])
    if not entries: parser.error("Config must contain datasets")
    score, threshold = float(config.get("score_threshold", 0.35)), float(config.get("iou_threshold", 0.33))
    nested_threshold = float(config.get("nested_box_containment_threshold", 0.90))
    split_threshold = float(config.get("split_box_gt_coverage_threshold", 0.90))
    business_labels = config.get("business_labels", ["hair", "stains"])
    if not isinstance(business_labels, list) or not business_labels or not all(isinstance(label, str) and label for label in business_labels): parser.error("business_labels must be a non-empty string list")
    if not all(0 <= value <= 1 for value in (score, threshold, nested_threshold, split_threshold)): parser.error("All thresholds must be between 0 and 1")
    root, base, datasets, problem_cases = make_output_dir(args.output_root), args.config.parent, [], []
    for index, entry in enumerate(entries, 1):
        gt_dir, pred_dir = base / entry["gt_dir"], base / entry["pred_dir"]
        if not gt_dir.is_dir() or not pred_dir.is_dir(): parser.error(f"Dataset path missing: {entry['name']}")
        folder = root / f"{index:02d}_{entry['name']}"; result = evaluate(gt_dir, pred_dir, folder, score, threshold, nested_threshold, split_threshold, business_labels, entry["name"])
        datasets.append({"name": entry["name"], "image_count": len(result["images"]), "totals": result["totals"], "metrics": result["metrics"], "business_image_metrics": result["business_image_metrics"], "report": str((folder / "algorithm_report.html").relative_to(root)), "business_report": str((folder / "business_report.html").relative_to(root))})
        for image in result["images"]:
            counts = image["counts"]
            issue_count = counts["false_positives"] + counts["false_negatives"]
            if not issue_count:
                continue
            priority = "高" if issue_count >= 5 else "中" if issue_count >= 2 else "一般"
            overlay = (folder / image["overlay"]).relative_to(root) if image["overlay"] else None
            problem_cases.append({"priority": priority, "dataset": entry["name"], "image": image["image"], "matches": counts["matches"], "false_positives": counts["false_positives"], "false_negatives": counts["false_negatives"], "issue_count": issue_count, "overlay": str(overlay) if overlay else None})
    keys = datasets[0]["totals"]; total = {key: sum(d["totals"][key] for d in datasets) for key in keys}
    business_image_metrics = {}
    for label in business_labels:
        aggregate = {key: sum(dataset["business_image_metrics"][label]["counts"][key] for dataset in datasets) for key in ("TP", "FN", "FP", "TN")}
        business_image_metrics[label] = {"counts": aggregate, "metrics": {"recall": rate(aggregate["TP"], aggregate["TP"] + aggregate["FN"]), "miss_rate": rate(aggregate["FN"], aggregate["TP"] + aggregate["FN"]), "false_positive_rate": rate(aggregate["FP"], aggregate["FP"] + aggregate["TN"])}}
    priority_rank = {"高": 2, "中": 1, "一般": 0}
    problem_cases.sort(key=lambda case: (case["issue_count"], priority_rank[case["priority"]]), reverse=True)
    task = {"evaluation_time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "totals": total, "metrics": {"detection_rate": rate(total["matches"], total["ground_truth"]), "miss_rate": rate(total["false_negatives"], total["ground_truth"]), "false_positive_rate": rate(total["false_positives"], total["pred_after_score_filter"])}, "business_image_metrics": business_image_metrics, "problem_cases": problem_cases, "datasets": datasets}
    (root / "task_result.json").write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8"); render_task(task, root); render_business_task(task, root)
    print(json.dumps({"output_dir": str(root), "totals": total, "metrics": task["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
