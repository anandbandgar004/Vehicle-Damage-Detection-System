"""Non-blocking soft verification of damage photos against verified RC details."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .ocr import extract_plate_candidates

NON_BODY_DAMAGE_CLASSES = {"tire_flat", "glass_shatter", "lamp_broken"}
NON_BODY_PARTS = {"headlight", "taillight", "windshield", "tire"}

COMPATIBLE_COLOR_GROUPS = {
    "black": {"black", "grey"},
    "grey": {"grey", "silver", "black"},
    "silver": {"silver", "grey", "white"},
    "white": {"white", "silver"},
    "blue": {"blue"},
    "red": {"red", "orange"},
    "orange": {"orange", "red"},
}


def _ocr_canonical(text: str) -> str:
    """Normalize common OCR confusions (0/O, 1/I, 5/S, 8/B) for plate comparison."""
    cleaned = re.sub(r"[^A-Z0-9]", "", str(text or "").upper())
    return (
        cleaned.replace("O", "0")
        .replace("I", "1")
        .replace("S", "5")
        .replace("B", "8")
    )


def plate_matches_rc(candidates: List[str], rc_vehicle_number: str) -> bool:
    """Return True if any OCR candidate contains/matches the RC vehicle number."""
    target_raw = re.sub(r"[^A-Z0-9]", "", str(rc_vehicle_number or "").upper())
    target_canon = _ocr_canonical(target_raw)
    if not target_raw:
        return False

    for cand in candidates:
        if target_raw in cand or cand == target_raw:
            return True
        if target_canon in _ocr_canonical(cand):
            return True
    return False


def detect_dominant_vehicle_color(image_bgr: np.ndarray) -> str:
    """Estimate dominant body color in center-weighted HSV space mapped to RC colors."""
    h, w = image_bgr.shape[:2]
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    crop = image_bgr[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else image_bgr

    resized = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Check chromatic pixels first (Red, Orange, Blue)
    sat_mask = (s_ch >= 55) & (v_ch >= 45)
    sat_ratio = float(np.mean(sat_mask))
    if sat_ratio >= 0.18:
        hues = h_ch[sat_mask]
        red_count = int(np.sum((hues <= 8) | (hues >= 165)))
        orange_count = int(np.sum((hues > 8) & (hues <= 24)))
        blue_count = int(np.sum((hues >= 95) & (hues <= 135)))
        best_color, best_cnt = max(
            [("Red", red_count), ("Orange", orange_count), ("Blue", blue_count)],
            key=lambda x: x[1],
        )
        if best_cnt >= len(hues) * 0.35:
            return best_color

    # Otherwise classify achromatic brightness (Black, Grey, Silver, White)
    median_v = float(np.median(v_ch))
    if median_v < 65:
        return "Black"
    if median_v < 145:
        return "Grey"
    if median_v < 200:
        return "Silver"
    return "White"


def _colors_compatible(detected: str, rc_color: str) -> bool:
    det_low = detected.lower().strip()
    rc_low = rc_color.lower().strip()
    if rc_low == "gray":
        rc_low = "grey"
    allowed = COMPATIBLE_COLOR_GROUPS.get(rc_low, {rc_low})
    return det_low in allowed


def verify_photos_against_rc(
    decoded_images: List[Tuple[str, np.ndarray, Optional[str]]],
    per_image_results: Optional[List[Dict[str, Any]]] = None,
    rc_vehicle_number: Optional[str] = None,
    rc_color: Optional[str] = None,
) -> Dict[str, Any]:
    """Run non-blocking plate OCR + body color checks across uploaded photos."""
    norm_plate = re.sub(r"[^A-Z0-9]", "", str(rc_vehicle_number or "").upper())
    norm_color = str(rc_color or "").strip()

    if not norm_plate and not norm_color:
        return {
            "status": "SKIPPED",
            "review_required": False,
            "plate_checked": False,
            "plate_matched": False,
            "plate_matched_images": [],
            "color_checked": False,
            "rc_color": None,
            "color_mismatches": [],
            "warnings": [],
            "per_image": [],
        }

    plate_matched = False
    plate_matched_images: List[str] = []
    color_mismatches: List[str] = []
    color_matches = 0
    color_checked_count = 0
    warnings: List[str] = []
    per_image_checks: List[Dict[str, Any]] = []

    results_iter = per_image_results if per_image_results is not None else [{}] * len(decoded_images)
    for (fname, img_bgr, req_part), img_res in zip(decoded_images, results_iter):
        entry: Dict[str, Any] = {"filename": fname}

        # 1. License plate OCR check (stop scanning once any image matches)
        if norm_plate and not plate_matched:
            candidates = extract_plate_candidates(img_bgr)
            matched_here = plate_matches_rc(candidates, norm_plate)
            entry["plate_matched"] = matched_here
            if matched_here:
                plate_matched = True
                plate_matched_images.append(fname)
        elif norm_plate:
            entry["plate_matched"] = None  # already matched on an earlier photo

        # 2. Body color check (skip if image only contains non-body damage or non-body part)
        if per_image_results is not None:
            dets = img_res.get("detections", [])
            has_body_damage = any(
                d.get("class_name") not in NON_BODY_DAMAGE_CLASSES for d in dets
            )
        else:
            norm_req_part = str(req_part or "").lower().strip()
            has_body_damage = norm_req_part not in NON_BODY_PARTS
        if norm_color and has_body_damage:
            color_checked_count += 1
            detected_color = detect_dominant_vehicle_color(img_bgr)
            is_compat = _colors_compatible(detected_color, norm_color)
            entry["detected_color"] = detected_color
            entry["color_match"] = is_compat
            if is_compat:
                color_matches += 1
            else:
                color_mismatches.append(fname)
                warnings.append(
                    f"Image '{fname}' dominant color ({detected_color}) differs from RC color ({norm_color})."
                )
        elif norm_color:
            entry["detected_color"] = None
            entry["color_match"] = None
            entry["color_note"] = "Skipped (no body-panel damage detected)"

        per_image_checks.append(entry)

    if norm_plate and not plate_matched:
        warnings.append(
            f"No license plate matching '{norm_plate}' was detected in the uploaded photos."
        )

    has_color_mismatch = len(color_mismatches) > 0
    if norm_plate and plate_matched and not has_color_mismatch:
        status = "VERIFIED"
        review_required = False
    elif has_color_mismatch:
        status = "REVIEW_REQUIRED"
        review_required = True
    elif (norm_plate and plate_matched) or (color_checked_count > 0 and color_matches > 0):
        status = "PARTIAL_MATCH"
        review_required = bool(norm_plate and not plate_matched)
    else:
        status = "REVIEW_REQUIRED"
        review_required = True

    return {
        "status": status,
        "review_required": review_required,
        "plate_checked": bool(norm_plate),
        "plate_matched": plate_matched,
        "plate_matched_images": plate_matched_images,
        "color_checked": bool(norm_color),
        "rc_color": norm_color or None,
        "color_mismatches": color_mismatches,
        "warnings": warnings,
        "per_image": per_image_checks,
    }
