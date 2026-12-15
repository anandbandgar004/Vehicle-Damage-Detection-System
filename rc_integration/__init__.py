"""Self-contained RC OCR and dataset verification package."""
from .ocr import extract_plate_candidates, extract_rc_fields
from .photo_verifier import detect_dominant_vehicle_color, verify_photos_against_rc
from .verifier import RCVerifier, normalize_vehicle_number, normalize_vin

__all__ = [
    "RCVerifier",
    "detect_dominant_vehicle_color",
    "extract_plate_candidates",
    "extract_rc_fields",
    "normalize_vehicle_number",
    "normalize_vin",
    "verify_photos_against_rc",
]
