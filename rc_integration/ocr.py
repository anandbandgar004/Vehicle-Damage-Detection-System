"""Lazy-loaded RapidOCR engine and Indian RC field parser."""
from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

KNOWN_BRANDS = [
    "Maruti Suzuki",
    "Honda",
    "Hyundai",
    "Kia",
    "Mahindra",
    "Maruti",
    "Suzuki",
    "Tata",
    "Toyota",
]

KNOWN_MODELS = sorted(
    [
        "Sonet",
        "Seltos",
        "City",
        "Amaze",
        "WR-V",
        "WRV",
        "Scorpio",
        "Fortuner",
        "Carens",
        "Innova",
        "Urban Cruiser",
        "Bolero",
        "Punch",
        "XUV700",
        "Glanza",
        "Altroz",
        "XUV300",
        "Tiago",
        "Nexon",
        "Harrier",
        "Creta",
        "Verna",
        "Venue",
        "Brezza",
        "Ertiga",
        "Ciaz",
        "Baleno",
        "Swift Dzire",
        "Swift",
        "WagonR",
        "Alto",
        "i10",
        "i20",
        "Alcazar",
    ],
    key=len,
    reverse=True,
)

KNOWN_COLORS = [
    "Black",
    "Blue",
    "Grey",
    "Gray",
    "Orange",
    "Red",
    "Silver",
    "White",
]

_VEH_REGEX = re.compile(r"\b([A-Z]{2}[A-Z0-9]{3,8}\d{3,5})\b", re.IGNORECASE)
_CHASSIS_REGEX = re.compile(
    r"\b([A-Z0-9](?:[A-Z0-9/\-]{15,18})[A-Z0-9])\b", re.IGNORECASE
)

_rapid_ocr_instance: Any = None
_ocr_lock = threading.Lock()


def _get_ocr_engine() -> Any:
    """Thread-safe lazy-load of RapidOCR on first RC/plate request."""
    global _rapid_ocr_instance
    if _rapid_ocr_instance is None:
        with _ocr_lock:
            if _rapid_ocr_instance is None:
                from rapidocr_onnxruntime import RapidOCR

                _rapid_ocr_instance = RapidOCR()
    return _rapid_ocr_instance


def _preprocess_variants(image_bgr: np.ndarray) -> List[np.ndarray]:
    """Generate clean + enhanced grayscale variants for robust OCR."""
    h, w = image_bgr.shape[:2]
    if min(h, w) < 800:
        scale = 800 / min(h, w)
        image_bgr = cv2.resize(
            image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
        )
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return [image_bgr, clahe]


def _clean_chassis(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", val.upper())


def _clean_vehicle_number(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", val.upper())


def _match_known(text: str, candidates: List[str]) -> Optional[str]:
    low = text.lower()
    for item in candidates:
        if re.search(rf"\b{re.escape(item.lower())}\b", low):
            return item
    return None


def parse_rc_lines(lines: List[str]) -> Dict[str, Optional[str]]:
    """Extract structured RC fields from OCR text lines."""
    fields: Dict[str, Optional[str]] = {
        "vehicle_number": None,
        "owner_name": None,
        "brand": None,
        "model": None,
        "color": None,
        "chassis_number": None,
    }

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if ":" in line:
            label_part, val_part = line.split(":", 1)
            label = label_part.lower().strip()
            val = val_part.strip()
        else:
            label, val = "", line

        if any(k in label for k in ("vehicle", "reg")) and not fields["vehicle_number"]:
            m = _VEH_REGEX.search(_clean_vehicle_number(val))
            if m:
                fields["vehicle_number"] = m.group(1).upper()
        elif "owner" in label and not fields["owner_name"]:
            cleaned = re.sub(r"[^A-Za-z\s\.']", "", val).strip()
            if len(cleaned) >= 2:
                fields["owner_name"] = cleaned
        elif any(k in label for k in ("brand", "make")) and not fields["brand"]:
            fields["brand"] = _match_known(val, KNOWN_BRANDS) or val
        elif "model" in label and not fields["model"]:
            fields["model"] = _match_known(val, KNOWN_MODELS) or val
        elif any(k in label for k in ("color", "colour")) and not fields["color"]:
            fields["color"] = _match_known(val, KNOWN_COLORS) or val
        elif any(k in label for k in ("chassis", "vin", "frame")) and not fields["chassis_number"]:
            cleaned = _clean_chassis(val)
            if len(cleaned) == 17:
                fields["chassis_number"] = cleaned

    # Fallback regex scan across all lines if label matching missed any identifier
    joined = " ".join(lines)
    if not fields["vehicle_number"]:
        m = _VEH_REGEX.search(joined)
        if m:
            fields["vehicle_number"] = _clean_vehicle_number(m.group(1))
    if not fields["chassis_number"]:
        m = _CHASSIS_REGEX.search(joined)
        if m:
            cleaned = _clean_chassis(m.group(1))
            if len(cleaned) == 17:
                fields["chassis_number"] = cleaned
    if not fields["brand"]:
        fields["brand"] = _match_known(joined, KNOWN_BRANDS)
    if not fields["model"]:
        fields["model"] = _match_known(joined, KNOWN_MODELS)
    if not fields["color"]:
        fields["color"] = _match_known(joined, KNOWN_COLORS)

    return fields


def extract_rc_fields(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Run RapidOCR on an RC image (with fallback contrast variant) and parse fields."""
    ocr = _get_ocr_engine()
    variants = _preprocess_variants(image_bgr)

    best_lines: List[str] = []
    best_fields: Dict[str, Optional[str]] = {}
    best_score = -1

    for variant in variants:
        result, _ = ocr(variant)
        lines = [str(item[1]).strip() for item in (result or []) if len(item) >= 2]
        parsed = parse_rc_lines(lines)
        score = sum(1 for v in parsed.values() if v)
        if score > best_score:
            best_score = score
            best_lines = lines
            best_fields = parsed
        if parsed.get("vehicle_number") and parsed.get("chassis_number") and parsed.get("model"):
            break

    status = "SUCCESS" if best_lines else "NO_TEXT_DETECTED"
    return {
        "ocr_status": status,
        "engine_used": "rapidocr_onnx",
        "extracted_fields": best_fields if status == "SUCCESS" else {},
        "raw_text": best_lines,
    }


def extract_plate_candidates(image_bgr: np.ndarray) -> List[str]:
    """Run RapidOCR on a vehicle photo and return normalized alphanumeric text candidates."""
    ocr = _get_ocr_engine()
    result, _ = ocr(image_bgr)
    candidates: List[str] = []
    for item in result or []:
        if len(item) >= 2 and item[1]:
            cleaned = re.sub(r"[^A-Z0-9]", "", str(item[1]).upper())
            if len(cleaned) >= 6:
                candidates.append(cleaned)
    return candidates
