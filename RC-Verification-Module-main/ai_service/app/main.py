"""
main.py — FastAPI application for RC OCR extraction.

Pipeline:
  1. Decode + preprocess image into multiple variants
  2. Run ensemble OCR (EasyOCR on all variants + optional Tesseract)
  3. Parse + vote on best field values across all variants
  4. Return structured OCRResponse
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.models import ExtractedFields, OCRResponse
from app.ocr_engine import OCREngine
from app.preprocessor import ImagePreprocessor
from app import rc_parser

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
DEBUG = os.getenv("DEBUG", "false").lower() in ("1", "true", "yes")
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------
preprocessor: ImagePreprocessor = None   # type: ignore[assignment]
ocr_engine:   OCREngine          = None  # type: ignore[assignment]
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "12000000"))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
OCR_ENGINE_MODE = os.getenv("OCR_ENGINE_MODE", "easyocr").lower()
MIN_FIELDS_FOR_PRIMARY = int(os.getenv("MIN_FIELDS_FOR_PRIMARY", "3"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global preprocessor, ocr_engine
    logger.info("Initialising ImagePreprocessor...")
    preprocessor = ImagePreprocessor()
    logger.info("Initialising OCREngine (EasyOCR — may take a few seconds)...")
    ocr_engine = OCREngine(enable_easyocr=OCR_ENGINE_MODE != "disabled")
    logger.info("AI Service ready.")
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Vehicle Damage Assessment — AI Service",
    description="Ensemble OCR microservice for Indian RC documents.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, object]:
    engine_ready = bool(
        ocr_engine
        and ocr_engine.enabled
        and (ocr_engine.reader or ocr_engine.worker_mode)
    )
    return {
        "status": "ok",
        "ocr_engine": "ready" if engine_ready else "disabled",
        "fallback_engine": "ready" if ocr_engine and ocr_engine.tesseract_available else "unavailable",
    }


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.post(
    "/ocr/extract",
    response_model=OCRResponse,
    summary="Extract RC fields from an uploaded image",
)
async def ocr_extract(file: UploadFile = File(...)) -> Any:
    """
    Accept a JPEG / PNG / WEBP RC image.
    Runs multi-variant preprocessing + ensemble OCR + voting parser.
    """
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail={"error": "Unsupported image type"})

    contents: bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"error": "Image exceeds 5 MB limit"})

    decoded = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=422, detail={"error": "Invalid image file"})
    height, width = decoded.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=422, detail={"error": "Image dimensions are too large"})

    temporary_path = None
    merged_texts: list[str] = []
    per_variant: dict[str, list[str]] = {}
    engine_used = "none"
    fallback_used = False
    try:
        with tempfile.NamedTemporaryFile(suffix=".image", delete=False) as handle:
            handle.write(contents)
            temporary_path = handle.name
        try:
            merged_texts = ocr_engine.extract_file(temporary_path)
            per_variant["easyocr"] = merged_texts
            engine_used = "easyocr"
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            logger.warning("Primary EasyOCR failed; checking Tesseract fallback: %s", exc)
    except ValueError:
        raise HTTPException(status_code=422, detail={"error": "Invalid image file"})
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass

    parsed = rc_parser.parse_ensemble(per_variant) if merged_texts else {}
    parsed_field_count = sum(value is not None for value in parsed.values())
    needs_fallback = (
        not merged_texts
        or parsed.get("vehicle_number") is None
        or parsed_field_count < MIN_FIELDS_FOR_PRIMARY
    )
    if needs_fallback and ocr_engine.tesseract_available:
        try:
            fallback_variants = preprocessor.process_variants(contents)
            fallback_texts = ocr_engine.extract_tesseract(fallback_variants["binarized"])
            if fallback_texts:
                per_variant["tesseract"] = fallback_texts
                merged_texts.extend(fallback_texts)
                fallback_used = True
                engine_used = "ensemble" if parsed else "tesseract"
                merged_texts = list(dict.fromkeys(merged_texts))
                parsed = rc_parser.parse_ensemble(per_variant)
        except Exception:
            logger.exception("Tesseract fallback failed.")
    elif needs_fallback:
        logger.warning("OCR result is incomplete and Tesseract fallback is unavailable.")

    if DEBUG:
        logger.debug("Per-variant OCR output:")
        for name, texts in per_variant.items():
            logger.debug("  [%s] %s", name, texts)
        logger.debug("Merged OCR texts (%d): %s", len(merged_texts), merged_texts)

    if not merged_texts:
        return OCRResponse(
            extracted_fields={},
            raw_text=[],
            ocr_status="NO_TEXT_DETECTED",
            engine_used="none",
            fallback_used=False,
        )

    if DEBUG:
        logger.debug("Parsed fields (ensemble): %s", parsed)

    logger.info(
        "OCR complete — vehicle_number=%s owner=%s brand=%s model=%s color=%s chassis=%s",
        parsed.get('vehicle_number'), parsed.get('owner_name'),
        parsed.get('brand'), parsed.get('model'),
        parsed.get('color'), parsed.get('chassis_number'),
    )

    extracted_fields = ExtractedFields(**parsed)

    return OCRResponse(
        extracted_fields=extracted_fields,
        raw_text=merged_texts,
        ocr_status="SUCCESS",
        engine_used=engine_used,
        fallback_used=fallback_used,
    )
