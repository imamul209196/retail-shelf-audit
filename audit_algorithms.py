import cv2
import numpy as np
import torch
from torchvision.ops import nms

sift = cv2.SIFT_create(nfeatures=600)
matcher = cv2.BFMatcher(cv2.NORM_L2)

def local_features(image):
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    scale = min(480 / max(h, w), 2.0)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    gray = cv2.resize(gray, size, interpolation=(
        cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    ))
    points, descriptors = sift.detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def verify_crop(crop, reference_features):
    src, a = reference_features
    dst, b = local_features(crop)
    if a is None or b is None or len(a) < 8 or len(b) < 8:
        return False

    pairs = matcher.knnMatch(a, b, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]

    # Count each crop keypoint only once.
    unique = {}
    for m in sorted(good, key=lambda match: match.distance):
        unique.setdefault(m.trainIdx, m)
    good = list(unique.values())
    if len(good) < 8:
        return False

    p = np.float32([src[m.queryIdx] for m in good])
    q = np.float32([dst[m.trainIdx] for m in good])
    H, mask = cv2.findHomography(p, q, cv2.RANSAC, 4.0)
    if H is None or mask is None:
        return False
    inliers = int(mask.sum())
    return inliers >= 8 and inliers / len(good) >= 0.40


def filter_detections(detections, min_conf, overlap):
    eligible = [d for d in detections if d["detector_confidence"] >= min_conf]
    if not eligible or overlap is None:
        return eligible

    boxes = torch.tensor([d["box"] for d in eligible], dtype=torch.float32)
    scores = torch.tensor([d["detector_confidence"] for d in eligible],
                          dtype=torch.float32)
    keep = nms(boxes, scores, overlap).tolist()
    return [eligible[i] for i in keep]


def assign_rows(detections, expected_rows):
    groups = [[] for _ in expected_rows]
    # A completely removed row can still contain real products in the photo.
    if not detections or not groups:
        return groups

    boxes = np.array([d["box"] for d in detections], dtype=float)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    y = (boxes[:, 1] + boxes[:, 3]) / 2
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    weights = np.array([d["detector_confidence"] for d in detections])

    # Estimate tilt from nearby, side-by-side boxes with similar center heights.
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    pairs = (
        (dx > 0.7 * np.median(widths))
        & (dx < 4 * np.median(widths))
        & (np.abs(dy) < 0.35 * np.median(heights))
    )
    slope = float(np.clip(np.median(dy[pairs] / dx[pairs]), -0.25, 0.25)) if pairs.any() else 0.0
    level = y - slope * (x - np.median(x))

    # Start row centers at evenly spaced quantiles, then refine by confidence.
    k = len(groups)
    centers = np.quantile(level, (np.arange(k) + 0.5) / k)
    for _ in range(20):
        labels = np.abs(level[:, None] - centers).argmin(axis=1)
        updated = centers.copy()
        for r in range(k):
            mask = labels == r
            if mask.any():
                updated[r] = np.average(level[mask], weights=weights[mask])
        updated.sort()
        if np.allclose(updated, centers):
            break
        centers = updated

    labels = np.abs(level[:, None] - centers).argmin(axis=1)
    for i in np.argsort(x, kind="stable"):
        groups[int(labels[i])].append(detections[i])
    return groups


def align_row(expected, observed, row_num):
    # Costs fixed before scoring. Skipping a low-confidence box is cheaper.
    m, n = len(expected), len(observed)
    cost = np.full((m + 1, n + 1), np.inf)
    move = np.empty((m + 1, n + 1), dtype=object)
    cost[0, 0] = 0.0

    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            choices = []
            if i and j:
                sku = observed[j - 1]["sku"]
                match_cost = 0.0 if sku == expected[i - 1] else (0.85 if sku is None else 1.0)
                choices.append((cost[i - 1, j - 1] + match_cost, "pair"))
            if i:
                choices.append((cost[i - 1, j] + 1.0, "missing"))
            if j:
                skip_cost = 0.35 + 0.65 * observed[j - 1]["detector_confidence"]
                choices.append((cost[i, j - 1] + skip_cost, "extra"))
            cost[i, j], move[i, j] = min(choices, key=lambda item: item[0])

    slots, extras = [], []
    i, j = m, n
    while i or j:
        action = move[i, j]
        if action == "extra":
            d = observed[j - 1]
            extras.append({"row": row_num, "detection_id": d["detection_id"], "box": d["box"]})
            j -= 1
            continue

        d = observed[j - 1] if action == "pair" else None
        if d is None:
            status = "missing"
        elif d["sku"] is None:
            status = "unknown"
        elif d["sku"] == expected[i - 1]:
            status = "correct"
        else:
            status = "misplaced"

        slots.append({
            "row": row_num, "edited_slot": i, "expected_sku": expected[i - 1],
            "status": status, "observed_sku": d["sku"] if d else None,
            "detection_id": d["detection_id"] if d else None,
            "box": d["box"] if d else None,
        })
        i -= 1
        if d is not None:
            j -= 1

    return slots[::-1], extras[::-1]
