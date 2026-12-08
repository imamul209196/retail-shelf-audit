
import csv
import json
from bisect import bisect_right
from collections import Counter
from difflib import SequenceMatcher
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from ultralytics import YOLO

ASSETS = Path(__file__).resolve().parent / "assets"

st.set_page_config(page_title="Retail Shelf Audit", layout="wide")

@st.cache_resource
def load_models():
    detector = YOLO(str(ASSETS / "best.pt"))
    cnn = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    cnn.fc = torch.nn.Identity()
    cnn.eval()

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ),
    ])
    with np.load(ASSETS / "gallery.npz", allow_pickle=False) as gallery:
        sku_ids = gallery["sku_ids"]
        vectors = gallery["features"]

    return detector, cnn, preprocess, sku_ids, vectors, Lock()

detector, cnn, preprocess, gallery_skus, gallery_vectors, model_lock = load_models()


@torch.inference_mode()
def predict_shelf(image, *, sku_index=None):
    sku_ids, index_vectors = (
        (gallery_skus, gallery_vectors) if sku_index is None else sku_index
    )

    image = image.convert("RGB")
    result = detector.predict(
        source=image,
        imgsz=320,
        conf=0.25,
        max_det=1000,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]

    boxes = result.boxes.xyxy.round().int().cpu().tolist()
    valid_boxes = [
        box for box in boxes
        if box[2] > box[0] and box[3] > box[1]
    ]

    predictions = []
    for start in range(0, len(valid_boxes), 32):
        batch_boxes = valid_boxes[start:start + 32]
        batch = torch.stack([
            preprocess(ImageOps.pad(image.crop(box), (224, 224), color="white"))
            for box in batch_boxes
        ])
        vectors = torch.nn.functional.normalize(cnn(batch), dim=1).numpy()
        scores = vectors @ index_vectors.T

        for box, row_scores in zip(batch_boxes, scores):
            best = int(row_scores.argmax())
            predictions.append({
                "box": box,
                "candidate": str(sku_ids[best]),
                "similarity": float(row_scores[best]),
            })

    return predictions


def run_audit(
    shelf_path, planned_rows, dividers, output_dir, threshold=0.80, *,
    sku_index=None,
):
    if len(planned_rows) != len(dividers) + 1 or not any(planned_rows):
        raise ValueError("Provide one divider between each pair of planogram rows.")

    with Image.open(shelf_path) as photo:
        image = photo.convert("RGB")

    predictions = predict_shelf(image, sku_index=sku_index)
    observed_rows = [[] for _ in planned_rows]

    for prediction in predictions:
        _, y1, _, y2 = prediction["box"]
        row_index = bisect_right(dividers, (y1 + y2) / (2 * image.height))
        sku = prediction["candidate"] if prediction["similarity"] >= threshold else None
        observed_rows[row_index].append({**prediction, "observed_sku": sku})

    slots, extras = [], []
    for row_num, (expected, observed) in enumerate(zip(planned_rows, observed_rows), 1):
        observed.sort(key=lambda item: item["box"][0])
        matcher = SequenceMatcher(
            a=expected,
            b=[item["observed_sku"] for item in observed],
            autojunk=False,
        )

        for _, a0, a1, b0, b1 in matcher.get_opcodes():
            for position, detection in zip_longest(range(a0, a1), observed[b0:b1]):
                if position is None:
                    extras.append({"row": row_num, "status": "extra", **detection})
                    continue

                slot = {
                    "row": row_num,
                    "slot": position + 1,
                    "expected_sku": expected[position],
                }
                if detection is None:
                    slot.update(box=None, candidate=None, similarity=None,
                                observed_sku=None, status="missing")
                else:
                    sku = detection["observed_sku"]
                    if sku is None:
                        status = "unknown"
                    elif sku == expected[position]:
                        status = "correct"
                    else:
                        status = "misplaced"
                    slot.update(detection, status=status)

                slots.append(slot)

    counts = Counter(slot["status"] for slot in slots)
    report = {
        "image": Path(shelf_path).name,
        "similarity_threshold": threshold,
        "gallery_size": len(gallery_skus) if sku_index is None else len(sku_index[0]),
        "detected_products": len(predictions),
        "expected_slots": len(slots),
        "compliance_percent": round(100 * counts["correct"] / len(slots), 2),
        "status_counts": dict(counts),
        "extra_detections": extras,
        "slots": slots,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "compliance.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (output_dir / "compliance.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(slots[0]))
        writer.writeheader()
        writer.writerows(slots)

    draw = ImageDraw.Draw(image)
    font_size = max(18, image.width // 110)
    font = ImageFont.load_default(size=font_size)
    colors = {"correct": "lime", "misplaced": "red", "unknown": "gold", "extra": "violet"}

    for item in slots + extras:
        if item["box"] is None:
            continue
        x1, y1, _, _ = item["box"]
        sku = item["observed_sku"]
        label = "/".join(sku.split("/")[-2:]) if sku else "unknown"
        color = colors[item["status"]]
        draw.rectangle(item["box"], outline=color, width=max(3, image.width // 450))
        draw.text((x1, max(0, y1 - font_size)), label, font=font,
                  fill=color, stroke_width=2, stroke_fill="black")

    image.save(output_dir / "annotated.jpg", quality=92)
    image.thumbnail((1200, 900))
    return report


def viva_gallery():
    if "viva_gallery" not in st.session_state:
        path = ASSETS / "viva_gallery.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as index:
                st.session_state.viva_gallery = (index["sku_ids"], index["features"])
        else:
            st.session_state.viva_gallery = (gallery_skus, gallery_vectors)
    return st.session_state.viva_gallery


st.title("Retail Shelf Audit")
audit_tab, add_tab = st.tabs(["Run audit", "Add a SKU"])

with audit_tab:
    inputs, results = st.columns([1, 2])
    with inputs:
        with st.form("audit"):
            photo = st.file_uploader(
                "Shelf photo", type=["jpg", "jpeg", "png", "webp"], key="shelf"
            )
            st.caption("Leave the photo blank to use the demo shelf.")
            planogram_text = st.text_area(
                "Planogram JSON",
                value=(ASSETS / "demo_planogram.json").read_text(encoding="utf-8"),
                height=275,
            )
            gallery_choice = st.selectbox("Gallery", ["Original", "Viva"])
            threshold = st.slider("Minimum SKU similarity", 0.0, 1.0, 0.80, 0.01)
            submitted = st.form_submit_button("Run audit", type="primary")

    with results:
        if submitted:
            st.session_state.pop("audit_result", None)
            try:
                layout = json.loads(planogram_text)
                rows, dividers = layout["rows"], layout["dividers"]
                if (
                    not isinstance(rows, list)
                    or not all(isinstance(row, list) for row in rows)
                    or not any(rows)
                    or not all(isinstance(sku, str) and sku.strip()
                               for row in rows for sku in row)
                ):
                    raise ValueError("Rows must contain SKU IDs ordered left to right.")
                if (
                    not isinstance(dividers, list)
                    or len(dividers) != len(rows) - 1
                    or not all(isinstance(x, (int, float)) and 0 < x < 1 for x in dividers)
                    or dividers != sorted(set(dividers))
                ):
                    raise ValueError("Use one increasing divider between each pair of rows.")

                index = viva_gallery() if gallery_choice == "Viva" else None
                with st.spinner("Checking the shelf…"), TemporaryDirectory() as folder:
                    output = Path(folder)
                    photo_path = ASSETS / "demo_shelf.jpg"
                    if photo is not None:
                        photo_path = output / "shelf_upload"
                        photo_path.write_bytes(photo.getvalue())

                    with model_lock:
                        report = run_audit(
                            shelf_path=photo_path,
                            planned_rows=rows,
                            dividers=dividers,
                            output_dir=output,
                            threshold=threshold,
                            sku_index=index,
                        )

                    st.session_state.audit_result = (
                        report,
                        (output / "annotated.jpg").read_bytes(),
                        (output / "compliance.csv").read_bytes(),
                        (output / "compliance.json").read_bytes(),
                    )
            except (KeyError, TypeError, ValueError, OSError) as exc:
                st.error(f"Could not run the audit. {exc}")

        if "audit_result" in st.session_state:
            report, annotated, csv_bytes, json_bytes = st.session_state.audit_result
            st.metric("Planogram compliance", f"{report['compliance_percent']:.2f}%")
            st.image(annotated, caption="Annotated shelf")
            st.dataframe(report["slots"], hide_index=True)
            csv_col, json_col = st.columns(2)
            csv_col.download_button(
                "Download CSV", csv_bytes, "compliance.csv", "text/csv", on_click="ignore"
            )
            json_col.download_button(
                "Download JSON", json_bytes, "compliance.json",
                "application/json", on_click="ignore"
            )
        else:
            st.caption("Run an audit to see the annotated shelf and slot results.")

with add_tab:
    st.caption("Added references are available in the Viva gallery during this session.")
    with st.form("add_sku"):
        sku = st.text_input("SKU ID").strip()
        reference = st.file_uploader(
            "Studio reference photo", type=["jpg", "jpeg", "png", "webp"], key="reference"
        )
        add_clicked = st.form_submit_button("Add to Viva gallery", type="primary")

    if add_clicked:
        ids, vectors = viva_gallery()
        if not sku or reference is None:
            st.error("Enter a SKU ID and upload one studio reference photo.")
        elif sku in ids:
            st.error("That SKU is already in the Viva gallery.")
        else:
            try:
                with Image.open(reference) as photo:
                    padded = ImageOps.pad(photo.convert("RGB"), (224, 224), color="white")
                    batch = preprocess(padded).unsqueeze(0)

                with model_lock, torch.inference_mode():
                    vector = torch.nn.functional.normalize(cnn(batch), dim=1).numpy()

                st.session_state.viva_gallery = (
                    np.append(ids, sku),
                    np.concatenate([vectors, vector], axis=0),
                )
                st.success(f"Added {sku}. Select Viva on the Run audit tab to use it.")
            except OSError:
                st.error("Could not open the reference photo.")
