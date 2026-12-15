"""
FastAPI Vehicle Damage Detection & Cost Prediction Pipeline
Combines YOLOv8s ONNX damage detection with RandomForest repair cost estimation.
"""
from contextlib import asynccontextmanager
from datetime import datetime
import html
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from rc_integration import RCVerifier, extract_rc_fields, verify_photos_against_rc

MAX_IMAGES = 5

DAMAGE_CLASSES = [
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "lamp_broken",
    "tire_flat",
]

AUTO_PART_MAP = {
    "glass_shatter": "windshield",
    "lamp_broken": "headlight",
    "tire_flat": "tire",
}

DEFAULT_BODY_PART = "front_bumper"

BASE_COSTS = {
    "dent": {"part": 200.0, "labor": 150.0, "paint": 100.0},
    "scratch": {"part": 100.0, "labor": 100.0, "paint": 150.0},
    "crack": {"part": 300.0, "labor": 200.0, "paint": 100.0},
    "glass_shatter": {"part": 500.0, "labor": 150.0, "paint": 50.0},
    "lamp_broken": {"part": 150.0, "labor": 100.0, "paint": 50.0},
    "tire_flat": {"part": 100.0, "labor": 50.0, "paint": 0.0},
}

ONNX_CANDIDATE_PATHS = [
    "runs/detect/runs/train/damage_detect_v2/weights/best.onnx",
    "best.onnx",
    "Vehicle Damage Detection app/best_damage_model.onnx",
]

COST_MODEL_CANDIDATES = [
    (
        "cost_model/cost_model.pkl",
        "cost_model/model_encoder.pkl",
        "cost_model/part_encoder.pkl",
    ),
    ("cost_model.pkl", "model_encoder.pkl", "part_encoder.pkl"),
]

# Global model state populated during FastAPI lifespan
model_state: Dict[str, Any] = {
    "onnx_session": None,
    "onnx_input_name": None,
    "onnx_path": None,
    "cost_model": None,
    "model_encoder": None,
    "part_encoder": None,
    "cost_model_path": None,
    "rc_verifier": None,
}


def load_models() -> None:
    """Load ONNX damage detection model and scikit-learn cost prediction artifacts."""
    for path in ONNX_CANDIDATE_PATHS:
        if os.path.exists(path):
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            available = set(ort.get_available_providers())
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or ["CPUExecutionProvider"]
            session = ort.InferenceSession(
                path, sess_options=session_options, providers=providers
            )
            model_state["onnx_session"] = session
            model_state["onnx_input_name"] = session.get_inputs()[0].name
            model_state["onnx_path"] = path
            break

    for model_p, model_enc_p, part_enc_p in COST_MODEL_CANDIDATES:
        if all(os.path.exists(p) for p in (model_p, model_enc_p, part_enc_p)):
            model_state["cost_model"] = joblib.load(model_p)
            model_state["model_encoder"] = joblib.load(model_enc_p)
            model_state["part_encoder"] = joblib.load(part_enc_p)
            model_state["cost_model_path"] = model_p
            break

    model_state["rc_verifier"] = RCVerifier()


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield
    model_state["onnx_session"] = None
    model_state["cost_model"] = None


app = FastAPI(
    title="Vehicle Damage Detection & Cost Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


def preprocess_image(
    image_bgr: np.ndarray, img_size: int = 640
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Letterbox-resize BGR image to (1, 3, img_size, img_size) RGB float32 in [0, 1]."""
    h, w = image_bgr.shape[:2]
    scale = img_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    padded[:new_h, :new_w] = resized

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    batch = np.expand_dims(chw, axis=0)
    return batch, scale, (h, w)


def _calculate_iou(box1: List[float], box2: List[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: List[Dict[str, Any]], iou_threshold: float) -> List[Dict[str, Any]]:
    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    while detections:
        best = detections.pop(0)
        kept.append(best)
        detections = [
            d
            for d in detections
            if _calculate_iou(best["bbox"], d["bbox"]) < iou_threshold
        ]
    return kept


def postprocess_yolov8_onnx(
    output: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """Decode YOLOv8 ONNX output of shape (1, 4+nc, N) into bounding-box detections."""
    preds = output[0].T  # (N, 4 + nc)
    boxes = preds[:, :4]
    class_scores = preds[:, 4 : 4 + len(DAMAGE_CLASSES)]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(preds)), class_ids]
    mask = confidences >= conf_threshold

    h_orig, w_orig = orig_shape
    detections: List[Dict[str, Any]] = []
    for box, cid, conf in zip(boxes[mask], class_ids[mask], confidences[mask]):
        cx, cy, bw, bh = box
        x1 = max(0.0, float((cx - bw / 2.0) / scale))
        y1 = max(0.0, float((cy - bh / 2.0) / scale))
        x2 = min(float(w_orig), float((cx + bw / 2.0) / scale))
        y2 = min(float(h_orig), float((cy + bh / 2.0) / scale))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            {
                "class_id": int(cid),
                "class_name": DAMAGE_CLASSES[int(cid)],
                "confidence": round(float(conf), 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )

    if detections:
        detections = _nms(detections, iou_threshold)
    return detections


def calculate_severity(
    confidence: float, bbox: List[float], orig_shape: Tuple[int, int]
) -> Tuple[str, float]:
    """Compute severity label and score clamped to [0.3, 1.0] for cost model compatibility."""
    x1, y1, x2, y2 = bbox
    area = max(0.0, (x2 - x1) * (y2 - y1))
    total_area = max(1, orig_shape[0] * orig_shape[1])
    area_ratio = min(area / total_area, 1.0)
    raw_score = min(confidence * 0.7 + area_ratio * 0.3, 1.0)
    clamped_score = round(max(0.3, raw_score), 3)

    if raw_score < 0.25:
        label = "low"
    elif raw_score < 0.60:
        label = "medium"
    else:
        label = "high"
    return label, clamped_score


def resolve_part(damage_class: str, requested_part: Optional[str] = None) -> str:
    """Resolve vehicle part from damage class and optional user-selected part."""
    norm_req = requested_part.lower().strip() if requested_part else None
    if damage_class == "lamp_broken" and norm_req == "taillight":
        return "taillight"
    if damage_class in AUTO_PART_MAP:
        return AUTO_PART_MAP[damage_class]
    return norm_req or DEFAULT_BODY_PART


def _cost_breakdown(total: float, damage_class: str) -> Dict[str, float]:
    base = BASE_COSTS.get(damage_class, BASE_COSTS["dent"])
    base_sum = base["part"] + base["labor"] + base["paint"]
    if base_sum <= 0:
        return {"part_cost": round(total, 2), "labor_cost": 0.0, "paint_cost": 0.0}
    return {
        "part_cost": round(total * (base["part"] / base_sum), 2),
        "labor_cost": round(total * (base["labor"] / base_sum), 2),
        "paint_cost": round(total * (base["paint"] / base_sum), 2),
    }


MODEL_ALIASES = {
    "swift dzire": "dzire",
    "grand i-10": "grand i10",
    "wagon r": "wagonr",
    "wr-v": "wrv",
}

BRAND_PREFIXES = (
    "maruti suzuki ",
    "maruti ",
    "suzuki ",
    "hyundai ",
    "honda ",
    "tata ",
    "mahindra ",
    "kia ",
    "toyota ",
)


def normalize_vehicle_model(raw_model: str, model_enc: Any = None) -> str:
    """Normalize RC/user vehicle model names to match model_encoder.pkl classes."""
    norm = " ".join(str(raw_model or "").lower().strip().split())
    for prefix in BRAND_PREFIXES:
        if norm.startswith(prefix):
            norm = norm[len(prefix) :].strip()
            break
    norm = MODEL_ALIASES.get(norm, norm)

    if model_enc is not None:
        classes = list(model_enc.classes_)
        if norm in classes:
            return norm
        for cls in sorted(classes, key=len, reverse=True):
            if cls in norm:
                return cls
    return norm


def predict_cost(
    damage_class: str,
    severity_label: str,
    severity_score: float,
    vehicle_model: str,
    part: str,
    cost_model: Any,
    model_enc: Any,
    part_enc: Any,
) -> Dict[str, Any]:
    """Predict repair cost using 3-feature ML model with rule-based fallback."""
    norm_model = normalize_vehicle_model(vehicle_model, model_enc)
    norm_part = part.lower().strip()

    if (
        cost_model is not None
        and model_enc is not None
        and part_enc is not None
        and norm_model in set(model_enc.classes_)
        and norm_part in set(part_enc.classes_)
    ):
        model_val = int(model_enc.transform([norm_model])[0])
        part_val = int(part_enc.transform([norm_part])[0])
        sev_val = max(0.3, min(float(severity_score), 1.0))
        features = np.array([[model_val, part_val, sev_val]], dtype=np.float64)
        pred = float(cost_model.predict(features)[0])
        total = round(max(pred, 0.0), 2)
        return {
            "total_cost": total,
            "method": "ml_model",
            "part_used": norm_part,
            "breakdown": _cost_breakdown(total, damage_class),
        }

    base = BASE_COSTS.get(damage_class, BASE_COSTS["dent"])
    mult = {"low": 0.8, "medium": 1.0, "high": 1.5}.get(severity_label, 1.0)
    total = round((base["part"] + base["labor"] + base["paint"]) * mult, 2)
    return {
        "total_cost": total,
        "method": "rule_based",
        "part_used": norm_part,
        "breakdown": {
            "part_cost": round(base["part"] * mult, 2),
            "labor_cost": round(base["labor"] * mult, 2),
            "paint_cost": round(base["paint"] * mult, 2),
        },
    }


@app.get("/", include_in_schema=False)
def index():
    """Serve the web frontend."""
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(html_path)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service and model readiness status."""
    onnx_ready = model_state["onnx_session"] is not None
    cost_ready = model_state["cost_model"] is not None
    rc_verifier = model_state["rc_verifier"]
    rc_ready = bool(rc_verifier and rc_verifier.loaded)
    return {
        "status": "ok" if (onnx_ready and cost_ready) else "degraded",
        "onnx_loaded": onnx_ready,
        "onnx_path": model_state["onnx_path"],
        "cost_model_loaded": cost_ready,
        "cost_model_path": model_state["cost_model_path"],
        "rc_dataset_loaded": rc_ready,
        "rc_records": rc_verifier.record_count if rc_verifier else 0,
    }


@app.get("/metadata")
def metadata() -> Dict[str, Any]:
    """Expose supported damage classes, vehicle models, and parts."""
    model_enc = model_state["model_encoder"]
    part_enc = model_state["part_encoder"]
    return {
        "max_images": MAX_IMAGES,
        "damage_classes": DAMAGE_CLASSES,
        "vehicle_models": list(model_enc.classes_) if model_enc is not None else [],
        "parts": list(part_enc.classes_) if part_enc is not None else [],
    }


def _validate_thresholds(conf_threshold: float, iou_threshold: float) -> None:
    if model_state["onnx_session"] is None:
        raise HTTPException(status_code=503, detail="Damage detection model not loaded.")
    if not 0.0 < conf_threshold <= 1.0 or not 0.0 < iou_threshold <= 1.0:
        raise HTTPException(
            status_code=422,
            detail="conf_threshold and iou_threshold must be between 0 and 1.",
        )


def _decode_image_bytes(raw_bytes: bytes, filename: str = "image") -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(
            status_code=400, detail=f"Uploaded image file '{filename}' is empty."
        )
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or unreadable image file '{filename}'.",
        )
    return image_bgr


def analyze_single_image(
    image_bgr: np.ndarray,
    vehicle_model: str,
    requested_part: Optional[str],
    conf_threshold: float,
    iou_threshold: float,
) -> Tuple[Tuple[int, int], List[Dict[str, Any]], float]:
    """Run detection -> severity -> cost estimation on one BGR image."""
    tensor, scale, orig_shape = preprocess_image(image_bgr)
    outputs = model_state["onnx_session"].run(
        None, {model_state["onnx_input_name"]: tensor}
    )
    detections = postprocess_yolov8_onnx(
        outputs[0],
        orig_shape,
        scale,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    enriched: List[Dict[str, Any]] = []
    raw_cost = 0.0
    for det in detections:
        sev_label, sev_score = calculate_severity(
            det["confidence"], det["bbox"], orig_shape
        )
        resolved_part = resolve_part(det["class_name"], requested_part)
        cost_info = predict_cost(
            damage_class=det["class_name"],
            severity_label=sev_label,
            severity_score=sev_score,
            vehicle_model=vehicle_model,
            part=resolved_part,
            cost_model=model_state["cost_model"],
            model_enc=model_state["model_encoder"],
            part_enc=model_state["part_encoder"],
        )
        raw_cost += cost_info["total_cost"]
        enriched.append(
            {
                **det,
                "severity": sev_label,
                "severity_score": sev_score,
                "part": resolved_part,
                "cost_estimate": cost_info,
            }
        )
    return orig_shape, enriched, round(raw_cost, 2)


def _parse_parts_input(
    parts: Optional[List[str]], num_images: int
) -> List[Optional[str]]:
    """Support either repeated form fields (parts=...) or a single JSON array string."""
    if not parts:
        return [None] * num_images
    if len(parts) == 1 and parts[0].strip().startswith("["):
        try:
            parsed = json.loads(parts[0])
            if isinstance(parsed, list):
                parts = [str(p) if p is not None else None for p in parsed]
        except json.JSONDecodeError:
            pass
    padded: List[Optional[str]] = []
    for idx in range(num_images):
        val = parts[idx] if idx < len(parts) else None
        padded.append(val.strip() if isinstance(val, str) and val.strip() else None)
    return padded


def run_batch_analysis(
    decoded_images: List[Tuple[str, np.ndarray, Optional[str]]],
    vehicle_model: str,
    conf_threshold: float,
    iou_threshold: float,
    rc_vehicle_number: Optional[str] = None,
    rc_color: Optional[str] = None,
    user_override_confirmed: bool = False,
) -> Dict[str, Any]:
    """Run detection across up to MAX_IMAGES and produce a deduplicated combined summary."""
    per_image: List[Dict[str, Any]] = []
    damage_counts: Dict[str, int] = {cls: 0 for cls in DAMAGE_CLASSES}
    severity_dist: Dict[str, int] = {"low": 0, "medium": 0, "high": 0}
    raw_total_cost = 0.0
    total_detections = 0

    # Deduplicate by (part, class_name) across angles so the same damage isn't billed twice
    dedup_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for idx, (filename, image_bgr, req_part) in enumerate(decoded_images):
        orig_shape, detections, img_raw_cost = analyze_single_image(
            image_bgr, vehicle_model, req_part, conf_threshold, iou_threshold
        )
        raw_total_cost += img_raw_cost
        total_detections += len(detections)

        for det in detections:
            damage_counts[det["class_name"]] = (
                damage_counts.get(det["class_name"], 0) + 1
            )
            severity_dist[det["severity"]] = severity_dist.get(det["severity"], 0) + 1

            key = (det["part"], det["class_name"])
            existing = dedup_map.get(key)
            if (
                existing is None
                or det["cost_estimate"]["total_cost"]
                > existing["cost_estimate"]["total_cost"]
            ):
                dedup_map[key] = {
                    **det,
                    "source_image": filename,
                    "image_index": idx,
                }

        per_image.append(
            {
                "image_index": idx,
                "filename": filename,
                "requested_part": req_part or DEFAULT_BODY_PART,
                "image_shape": {"height": orig_shape[0], "width": orig_shape[1]},
                "num_detections": len(detections),
                "raw_estimated_cost": img_raw_cost,
                "detections": detections,
            }
        )

    deduplicated_items = list(dedup_map.values())
    dedup_total_cost = round(
        sum(item["cost_estimate"]["total_cost"] for item in deduplicated_items), 2
    )
    photo_verification = verify_photos_against_rc(
        decoded_images=decoded_images,
        per_image_results=per_image,
        rc_vehicle_number=rc_vehicle_number,
        rc_color=rc_color,
    )
    photo_verification["user_override_confirmed"] = bool(user_override_confirmed)

    return {
        "vehicle_model": vehicle_model.lower().strip(),
        "total_images": len(decoded_images),
        "total_detections": total_detections,
        "unique_damaged_items": len(deduplicated_items),
        "raw_total_cost": round(raw_total_cost, 2),
        "total_estimated_cost": dedup_total_cost,
        "damage_counts": {k: v for k, v in damage_counts.items() if v > 0},
        "severity_distribution": severity_dist,
        "photo_verification": photo_verification,
        "deduplicated_items": deduplicated_items,
        "per_image": per_image,
    }


def _annotate_image_jpeg(
    image_bgr: np.ndarray, detections: List[Dict[str, Any]], max_width: int = 800
) -> io.BytesIO:
    """Draw bounding boxes on a copy of image_bgr and encode as compressed JPEG in memory."""
    annotated = image_bgr.copy()
    sev_colors = {
        "low": (34, 197, 94),
        "medium": (11, 158, 245),
        "high": (68, 68, 239),
    }
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        color = sev_colors.get(det["severity"], (248, 189, 56))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {det['confidence'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, y_top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    h, w = annotated.shape[:2]
    if w > max_width:
        scale = max_width / w
        annotated = cv2.resize(
            annotated, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image.")
    return io.BytesIO(buf.tobytes())


def build_insurance_pdf(
    batch_result: Dict[str, Any],
    decoded_images: List[Tuple[str, np.ndarray, Optional[str]]],
    claim_number: Optional[str] = None,
    owner_name: Optional[str] = None,
    vehicle_number: Optional[str] = None,
    chassis_number: Optional[str] = None,
    rc_verified: bool = False,
) -> io.BytesIO:
    """Build a structured insurance-style PDF assessment report in memory."""
    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buf,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=12,
        spaceAfter=6,
    )
    small_muted = ParagraphStyle(
        "SmallMuted",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
    )

    report_id = claim_number or f"CLM-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    story: List[Any] = [
        Paragraph("VEHICLE DAMAGE INSURANCE ASSESSMENT REPORT", title_style),
        Paragraph(
            f"Report ID: <b>{report_id}</b> &nbsp;|&nbsp; Generated: <b>{generated_at}</b>",
            small_muted,
        ),
        Spacer(1, 10),
    ]

    # Claim & Summary Table
    sev = batch_result["severity_distribution"]
    pv = batch_result.get("photo_verification") or {}
    rc_badge = "VERIFIED" if rc_verified else "UNVERIFIED / MANUAL"
    photo_check_label = pv.get("status", "SKIPPED")
    if pv.get("review_required") and pv.get("user_override_confirmed"):
        photo_check_label += " (ALLOWED BY USER)"
    meta_rows = [
        ["Vehicle Model", batch_result["vehicle_model"].upper(), "Owner / Claimant", owner_name or "N/A"],
        ["Vehicle Reg. No.", (vehicle_number or "N/A").upper(), "Chassis No.", (chassis_number or "N/A").upper()],
        ["RC Status", rc_badge, "Photo Check (Soft)", photo_check_label],
        ["Images Inspected", str(batch_result["total_images"]), "Total Raw Detections", str(batch_result["total_detections"])],
        ["Unique Damaged Items", str(batch_result["unique_damaged_items"]), "Severity (L / M / H)", f"{sev['low']} / {sev['medium']} / {sev['high']}"],
        ["Raw Unmerged Cost", f"INR {batch_result['raw_total_cost']:,.2f}", "Recommended Total Estimate", f"INR {batch_result['total_estimated_cost']:,.2f}"],
    ]
    meta_table = Table(meta_rows, colWidths=[1.4 * inch, 1.9 * inch, 1.6 * inch, 1.9 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 5), (3, 5), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    if pv.get("warnings"):
        story.append(Spacer(1, 8))
        note_style = ParagraphStyle(
            "PhotoNotes",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#78350f"),
        )
        override_tag = (
            " &mdash; <b>ALLOWED BY USER OVERRIDE</b>"
            if pv.get("user_override_confirmed")
            else ""
        )
        bullet_lines = "<br/>".join(
            f"&bull; {html.escape(str(w))}" for w in pv["warnings"]
        )
        notes_para = Paragraph(
            f"<b>PHOTO VERIFICATION NOTES ({html.escape(str(pv.get('status', 'REVIEW_REQUIRED')))}{override_tag}):</b><br/>{bullet_lines}",
            note_style,
        )
        notes_table = Table([[notes_para]], colWidths=[6.8 * inch])
        notes_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#d97706")),
                    ("LINEBEFORE", (0, 0), (0, -1), 4.0, colors.HexColor("#d97706")),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(notes_table)

    # Itemized Cost Breakdown (Deduplicated)
    story.append(Paragraph("1. Itemized Repair Cost Estimate (Deduplicated by Part & Damage)", section_style))
    dedup_items = batch_result["deduplicated_items"]
    if dedup_items:
        cost_rows = [
            ["#", "Part", "Damage", "Severity", "Conf.", "Part (INR)", "Labor (INR)", "Paint (INR)", "Total (INR)"]
        ]
        for i, item in enumerate(dedup_items, start=1):
            c = item["cost_estimate"]
            b = c["breakdown"]
            cost_rows.append(
                [
                    str(i),
                    item["part"].replace("_", " ").title(),
                    item["class_name"].replace("_", " ").title(),
                    item["severity"].upper(),
                    f"{item['confidence'] * 100:.0f}%",
                    f"{b['part_cost']:,.2f}",
                    f"{b['labor_cost']:,.2f}",
                    f"{b['paint_cost']:,.2f}",
                    f"{c['total_cost']:,.2f}",
                ]
            )
        cost_rows.append(
            ["", "", "", "", "", "", "", "TOTAL", f"INR {batch_result['total_estimated_cost']:,.2f}"]
        )
        cost_table = Table(
            cost_rows,
            colWidths=[0.3 * inch, 1.05 * inch, 0.95 * inch, 0.65 * inch, 0.5 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.95 * inch],
        )
        cost_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                    ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e2e8f0")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(cost_table)
    else:
        story.append(Paragraph("No vehicle damage detected across the submitted images.", styles["Normal"]))

    # Visual Inspection per image
    story.append(Paragraph("2. Visual Inspection & Annotated Evidence", section_style))
    for img_res, (fname, img_bgr, _) in zip(batch_result["per_image"], decoded_images):
        story.append(
            Paragraph(
                f"<b>Image {img_res['image_index'] + 1}: {fname}</b> "
                f"(Assigned Part: {img_res['requested_part'].replace('_', ' ').title()} | "
                f"Detections: {img_res['num_detections']})",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 4))
        img_stream = _annotate_image_jpeg(img_bgr, img_res["detections"])
        h, w = img_bgr.shape[:2]
        disp_w = min(4.8 * inch, 4.8 * inch)
        disp_h = disp_w * (h / max(1, w))
        if disp_h > 3.0 * inch:
            disp_h = 3.0 * inch
            disp_w = disp_h * (w / max(1, h))
        story.append(RLImage(img_stream, width=disp_w, height=disp_h))
        story.append(Spacer(1, 8))

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Disclaimer: This report is generated by an automated AI vision and cost estimation pipeline. "
            "Final repair costs are subject to physical inspection by an authorized surveyor.",
            small_muted,
        )
    )

    doc.build(story)
    pdf_buf.seek(0)
    return pdf_buf


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    vehicle_model: str = Form("swift"),
    part: Optional[str] = Form(None),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
) -> Dict[str, Any]:
    """Run damage detection -> severity scoring -> cost prediction on a single uploaded image."""
    _validate_thresholds(conf_threshold, iou_threshold)
    raw_bytes = await image.read()
    image_bgr = _decode_image_bytes(raw_bytes, image.filename or "image")

    orig_shape, enriched, total_cost = await run_in_threadpool(
        analyze_single_image,
        image_bgr,
        vehicle_model,
        part,
        conf_threshold,
        iou_threshold,
    )

    return {
        "vehicle_model": vehicle_model.lower().strip(),
        "image_shape": {"height": orig_shape[0], "width": orig_shape[1]},
        "num_detections": len(enriched),
        "total_estimated_cost": total_cost,
        "detections": enriched,
    }


async def _read_batch_inputs(
    images: List[UploadFile], parts: Optional[List[str]]
) -> List[Tuple[str, np.ndarray, Optional[str]]]:
    if not images:
        raise HTTPException(status_code=400, detail="At least 1 image is required.")
    if len(images) > MAX_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_IMAGES} images allowed per request (received {len(images)}).",
        )
    parsed_parts = _parse_parts_input(parts, len(images))
    decoded: List[Tuple[str, np.ndarray, Optional[str]]] = []
    for idx, upload in enumerate(images):
        fname = upload.filename or f"image_{idx + 1}.jpg"
        raw_bytes = await upload.read()
        img_bgr = _decode_image_bytes(raw_bytes, fname)
        decoded.append((fname, img_bgr, parsed_parts[idx]))
    return decoded


@app.post("/rc/check-photos")
async def rc_check_photos(
    images: List[UploadFile] = File(...),
    parts: Optional[List[str]] = Form(None),
    rc_vehicle_number: Optional[str] = Form(None),
    rc_color: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Pre-check uploaded damage photos against verified RC details before detection/cost."""
    decoded = await _read_batch_inputs(images, parts)
    return await run_in_threadpool(
        verify_photos_against_rc,
        decoded,
        None,
        rc_vehicle_number,
        rc_color,
    )


@app.post("/predict-batch")
async def predict_batch(
    images: List[UploadFile] = File(...),
    vehicle_model: str = Form("swift"),
    parts: Optional[List[str]] = Form(None),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    rc_vehicle_number: Optional[str] = Form(None),
    rc_color: Optional[str] = Form(None),
    user_override_confirmed: bool = Form(False),
) -> Dict[str, Any]:
    """Run combined multi-image damage detection and deduplicated cost estimation (max 5 images)."""
    _validate_thresholds(conf_threshold, iou_threshold)
    decoded = await _read_batch_inputs(images, parts)
    return await run_in_threadpool(
        run_batch_analysis,
        decoded,
        vehicle_model,
        conf_threshold,
        iou_threshold,
        rc_vehicle_number,
        rc_color,
        user_override_confirmed,
    )


@app.post("/rc/extract")
async def rc_extract(image: UploadFile = File(...)) -> Dict[str, Any]:
    """Extract Indian RC document fields using lazy-loaded RapidOCR."""
    raw_bytes = await image.read()
    image_bgr = _decode_image_bytes(raw_bytes, image.filename or "rc_image")
    result = await run_in_threadpool(extract_rc_fields, image_bgr)
    fields = result.get("extracted_fields") or {}
    if fields.get("model"):
        fields["cost_model_vehicle"] = normalize_vehicle_model(
            fields["model"], model_state["model_encoder"]
        )
    return result


@app.post("/rc/verify")
def rc_verify(
    vehicle_number: str = Form(...),
    chassis_number: str = Form(...),
    ocr_vehicle_number: Optional[str] = Form(None),
    ocr_chassis_number: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Verify confirmed RC identifiers against the vehicle dataset."""
    verifier: Optional[RCVerifier] = model_state["rc_verifier"]
    if verifier is None or not verifier.loaded:
        raise HTTPException(status_code=503, detail="RC dataset not loaded.")
    try:
        res = verifier.verify(
            vehicle_number=vehicle_number,
            chassis_number=chassis_number,
            ocr_vehicle_number=ocr_vehicle_number,
            ocr_chassis_number=ocr_chassis_number,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    vehicle = res.get("vehicle")
    if vehicle and vehicle.get("model"):
        res["cost_model_vehicle"] = normalize_vehicle_model(
            vehicle["model"], model_state["model_encoder"]
        )
    else:
        res["cost_model_vehicle"] = None
    return res


@app.post("/report/pdf")
async def generate_pdf_report(
    images: List[UploadFile] = File(...),
    vehicle_model: str = Form("swift"),
    parts: Optional[List[str]] = Form(None),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    claim_number: Optional[str] = Form(None),
    owner_name: Optional[str] = Form(None),
    vehicle_number: Optional[str] = Form(None),
    chassis_number: Optional[str] = Form(None),
    rc_verified: bool = Form(False),
    rc_color: Optional[str] = Form(None),
    user_override_confirmed: bool = Form(False),
) -> StreamingResponse:
    """Analyze up to 5 images and return a downloadable insurance-style PDF report."""
    _validate_thresholds(conf_threshold, iou_threshold)
    decoded = await _read_batch_inputs(images, parts)
    batch_result = await run_in_threadpool(
        run_batch_analysis,
        decoded,
        vehicle_model,
        conf_threshold,
        iou_threshold,
        vehicle_number if rc_verified else None,
        rc_color if rc_verified else None,
        user_override_confirmed,
    )
    pdf_stream = await run_in_threadpool(
        build_insurance_pdf,
        batch_result,
        decoded,
        claim_number,
        owner_name,
        vehicle_number,
        chassis_number,
        rc_verified,
    )
    return StreamingResponse(
        pdf_stream,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="vehicle_damage_insurance_report.pdf"'
        },
    )
