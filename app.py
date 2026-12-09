import csv
import io
import json
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from PIL import ImageOps
from torchvision import transforms
from ultralytics import YOLO

from audit_algorithms import align_row, assign_rows, filter_detections, local_features, verify_crop

ASSETS = Path(__file__).resolve().parent / "assets"
SETTINGS = json.loads((ASSETS / "settings.json").read_text())
PACKS = json.loads((ASSETS / "ref_packs.json").read_text())
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
st.set_page_config(page_title="Retail Shelf Audit", layout="wide")


@st.cache_resource
def load_models():
    detector = YOLO(str(ASSETS / "detector.pt"))
    encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                             pretrained=True, trust_repo=True).eval()
    with np.load(ASSETS / "dinov2_gallery.npz", allow_pickle=False) as index:
        ids = index["sku_ids"].tolist()
        vectors = torch.from_numpy(index["features"])
    return detector, encoder, ids, vectors, Lock()


@torch.inference_mode()
def embed(images, encoder):
    batch = torch.stack([TRANSFORM(ImageOps.pad(im.convert("RGB"), (224, 224), color="white"))
                         for im in images])
    return torch.nn.functional.normalize(encoder(batch).float(), dim=1)


@lru_cache(maxsize=96)
def studio_features(sku):
    with ZipFile(ASSETS / PACKS[sku]) as pack:
        with Image.open(io.BytesIO(pack.read(sku))) as image:
            return local_features(image)


def validate_layout(text):
    layout = json.loads(text)
    rows = layout.get("rows") if isinstance(layout, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, list) for r in rows) or not any(rows):
        raise ValueError("Provide rows containing the expected SKU IDs.")
    if not all(isinstance(s, str) and s.strip() for r in rows for s in r):
        raise ValueError("Each slot needs a SKU ID.")
    dividers = layout.get("dividers")
    if dividers is not None and (
        not isinstance(dividers, list) or len(dividers) != len(rows) - 1
        or not all(type(v) in (float, int) and 0 < v < 1 for v in dividers)
        or dividers != sorted(set(dividers))
    ):
        raise ValueError("Use increasing row dividers between 0 and 1, or omit dividers for automatic rows.")
    return rows, dividers


@torch.inference_mode()
def audit(image, rows, dividers, threshold, models, changes):
    detector, encoder, base_ids, base_vectors, _ = models
    keep = [i for i, sku in enumerate(base_ids) if sku not in changes]
    added = {sku: entry for sku, entry in changes.items() if entry is not None}
    ids = [base_ids[i] for i in keep] + list(added)
    vectors = base_vectors[keep] if changes else base_vectors
    if added:
        vectors = torch.cat([vectors] + [entry[0] for entry in added.values()])
    if len(ids) < 2:
        raise ValueError("At least two SKUs are required to compare the top two scores.")

    pred = detector.predict(image, device="cpu", verbose=False, **SETTINGS["detector_settings"])[0]
    detections = [
        {"detection_id": i, "box": box, "detector_confidence": conf}
        for i, (box, conf) in enumerate(zip(pred.boxes.xyxy.tolist(), pred.boxes.conf.tolist()))
    ]
    filt = SETTINGS["filter_settings"]
    detections = filter_detections(detections, filt["min_conf"], filt["nms_iou"])
    observed = []
    for start in range(0, len(detections), 32):
        crops, valid = [], []
        for d in detections[start:start + 32]:
            lo = np.floor(np.clip(d["box"][:2], [0, 0], image.size)).astype(int)
            hi = np.ceil(np.clip(d["box"][2:], [0, 0], image.size)).astype(int)
            if np.all(hi > lo):
                crops.append(image.crop((*lo, *hi)))
                valid.append(d)
        if not crops:
            continue
        scores, ranks = (embed(crops, encoder) @ vectors.T).topk(2, dim=1)
        for crop, d, values, indices in zip(crops, valid, scores.tolist(), ranks.tolist()):
            sku = ids[indices[0]]
            score = values[0] + (values[0] - values[1])
            accepted = False
            if score >= threshold:
                reference = added[sku][1] if sku in added else studio_features(sku)
                accepted = verify_crop(crop, reference)
            observed.append({**d, "sku": sku if accepted else None,
                             "candidate": sku, "recognition_score": score})
    if dividers is None:
        groups = assign_rows(observed, rows)
    else:
        groups = [[] for _ in rows]
        for d in sorted(observed, key=lambda d: d["box"][0]):
            y = (d["box"][1] + d["box"][3]) / (2 * image.height)
            groups[bisect_right(dividers, y)].append(d)

    slots, extras = [], []
    by_id = {d["detection_id"]: d for d in observed}
    for r, (expected, group) in enumerate(zip(rows, groups), 1):
        matched, extra = align_row(expected, group, r)
        for item in matched:
            item["slot"] = item.pop("edited_slot")
        for item in extra:
            item.update(status="extra", observed_sku=by_id[item["detection_id"]]["sku"])
        slots.extend(matched)
        extras.extend(extra)
    for item in slots + extras:
        detection = by_id.get(item["detection_id"], {})
        item.update(candidate=detection.get("candidate"), recognition_score=detection.get("recognition_score"))
    counts = Counter(item["status"] for item in slots)
    return {"compliance_percent": round(100 * counts["correct"] / len(slots), 2),
            "status_counts": dict(counts), "expected_slots": len(slots),
            "gallery_size": len(ids), "detected_products": len(observed),
            "recognition_threshold": threshold, "slots": slots, "extra_detections": extras}


def export(report, image):
    csv_io = io.StringIO()
    columns = ["row", "slot", "status", "expected_sku", "observed_sku", "candidate",
               "recognition_score", "detection_id", "box"]
    writer = csv.DictWriter(csv_io, fieldnames=columns)
    writer.writeheader()
    colors = {"correct": "lime", "unknown": "gold", "misplaced": "red", "extra": "violet"}
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(14, image.width // 125))
    for item in report["slots"] + report["extra_detections"]:
        writer.writerow(item)
        if item["box"] is not None:
            box, status = item["box"], item["status"]
            draw.rectangle(box, outline=colors[status], width=max(2, image.width // 550))
            sku = item["observed_sku"] or "unknown"
            draw.text(tuple(box[:2]), f"{status} {'/'.join(sku.split('/')[-2:])}",
                      font=font, fill=colors[status], stroke_width=1, stroke_fill="black")
    jpg = io.BytesIO()
    image.save(jpg, format="JPEG", quality=90)
    return report, jpg.getvalue(), csv_io.getvalue(), json.dumps(report, indent=2)


st.title("Retail Shelf Audit")
audit_tab, viva_tab = st.tabs(["Run audit", "Add or remove a SKU"])
changes = st.session_state.setdefault("viva_changes", {})
with audit_tab:
    inputs, results = st.columns([1, 2])
    with inputs, st.form("audit"):
        photo = st.file_uploader("Shelf photo", type=["jpg", "jpeg", "png", "webp"])
        st.caption("Leave the photo blank to use the demo shelf.")
        plan = st.text_area("Planogram JSON", (ASSETS / "demo_planogram.json").read_text(), height=260)
        choice = st.selectbox("Gallery", ["Original", "Viva"])
        threshold = st.number_input("Minimum recognition score", value=SETTINGS["rejection_threshold"],
                                    step=0.01, format="%.6f")
        submitted = st.form_submit_button("Run audit", type="primary")
    with results:
        if submitted:
            st.session_state.pop("result", None)
            try:
                rows, dividers = validate_layout(plan)
                with Image.open(photo if photo else ASSETS / "demo_shelf.jpg") as f:
                    image = ImageOps.exif_transpose(f).convert("RGB")
                with st.spinner("Checking shelf…"):
                    models = load_models()
                    with models[-1]:
                        report = audit(image, rows, dividers, threshold, models,
                                       changes if choice == "Viva" else {})
                    report.update(image=photo.name if photo else "demo_shelf.jpg", gallery=choice)
                    st.session_state.result = export(report, image)
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Audit could not finish. {exc}")
        if "result" in st.session_state:
            report, image, csv_text, json_text = st.session_state.result
            st.metric("Planogram compliance", f"{report['compliance_percent']:.2f}%")
            st.image(image, caption="Annotated shelf")
            st.dataframe(report["slots"], hide_index=True)
            st.download_button("Download annotated shelf", image, "annotated.jpg", "image/jpeg")
            st.download_button("Download CSV", csv_text, "compliance.csv", "text/csv")
            st.download_button("Download JSON", json_text, "compliance.json", "application/json")

with viva_tab:
    st.caption("Changes apply to the Viva gallery in this browser session.")
    with st.form("index"):
        operation = st.radio("Operation", ["Add", "Remove"], horizontal=True)
        sku = st.text_input("SKU ID").strip()
        ref = st.file_uploader("Studio photo for adding a SKU", type=["jpg", "jpeg", "png", "webp"])
        submit = st.form_submit_button("Apply gallery change")
    if submit:
        try:
            if not sku:
                raise ValueError("Enter a SKU ID.")
            active = changes[sku] is not None if sku in changes else sku in PACKS
            if operation == "Remove":
                if not active:
                    raise ValueError("This SKU is absent from the Viva gallery.")
                changes[sku] = None
            else:
                if active or ref is None:
                    raise ValueError("Adding requires a new or removed SKU ID and one studio photo.")
                with Image.open(ref) as f:
                    reference = ImageOps.exif_transpose(f).convert("RGB")
                models = load_models()
                with models[-1]:
                    entry = (embed([reference], models[1]), local_features(reference))
                changes[sku] = entry
            st.success(f"Viva gallery updated for {sku}.")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
