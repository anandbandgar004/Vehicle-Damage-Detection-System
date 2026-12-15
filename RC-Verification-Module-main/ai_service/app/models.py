from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel


class ExtractedFields(BaseModel):
    """Structured fields extracted from an RC image by the RC_Parser."""

    vehicle_number: Optional[str] = None
    owner_name: Optional[str] = None
    brand: Optional[str] = None
    model: Optional[str] = None
    color: Optional[str] = None
    chassis_number: Optional[str] = None


class OCRResponse(BaseModel):
    """
    Response returned by the POST /ocr/extract endpoint.

    - ocr_status "SUCCESS"          → extracted_fields is an ExtractedFields object
    - ocr_status "NO_TEXT_DETECTED" → extracted_fields is an empty dict {}
    """

    extracted_fields: Union[ExtractedFields, Dict]
    raw_text: List[str]
    ocr_status: Literal["SUCCESS", "NO_TEXT_DETECTED"]
    engine_used: Literal["easyocr", "tesseract", "ensemble", "none"] = "none"
    fallback_used: bool = False
