"""
ocr_engine.py — Hybrid OCR engine with EasyOCR primary + Tesseract fallback.

Ensemble strategy:
  1. Run EasyOCR on the primary (enhanced) variant with confidence scores.
  2. Run EasyOCR on all other variants.
  3. Optionally run Tesseract on the binarized variant if available.
  4. Merge all results: deduplicate, prefer high-confidence detections.
  5. Return a ranked, deduplicated list of text strings.
"""
from __future__ import annotations

import logging
import json
import os
import re
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher

import numpy as np
logger = logging.getLogger(__name__)

# Tesseract is optional — gracefully skip if not installed
try:
    import pytesseract
    _TESSERACT_COMMAND = os.getenv("TESSERACT_CMD")
    if _TESSERACT_COMMAND:
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_COMMAND
    try:
        pytesseract.get_tesseract_version()
        _TESSERACT_AVAILABLE = True
        logger.info("Tesseract executable available — fallback enabled.")
    except (OSError, pytesseract.TesseractNotFoundError):
        _TESSERACT_AVAILABLE = False
        logger.warning("pytesseract is installed but the Tesseract executable is unavailable.")
except ImportError:
    _TESSERACT_AVAILABLE = False
    logger.info("pytesseract is not installed — using EasyOCR only.")

# Minimum confidence threshold for EasyOCR detections
_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.2"))
_OCR_TIMEOUT_SECONDS = float(os.getenv("OCR_TIMEOUT_SECONDS", "120"))


def _normalise(text: str) -> str:
    """Lowercase, collapse whitespace — used for deduplication comparison."""
    return re.sub(r'\s+', ' ', text.strip().lower())


def _is_duplicate(a: str, b: str, threshold: float = 0.85) -> bool:
    """Return True if two strings are similar enough to be the same detection."""
    return SequenceMatcher(None, _normalise(a), _normalise(b)).ratio() >= threshold


def _deduplicate(texts: list[str]) -> list[str]:
    """Remove near-duplicate strings, keeping the first occurrence."""
    unique: list[str] = []
    for candidate in texts:
        if not candidate.strip():
            continue
        if not any(_is_duplicate(candidate, existing) for existing in unique):
            unique.append(candidate)
    return unique


class OCREngine:
    """
    Hybrid OCR engine.

    Primary  : EasyOCR (LSTM-based, handles printed + handwritten text)
    Secondary: Tesseract (if installed, used on binarized variant)
    """

    def __init__(self, enable_easyocr: bool = True):
        self.reader = None
        self.enabled = enable_easyocr
        self.worker_mode = os.getenv("OCR_WORKER_MODE", "subprocess").lower() == "subprocess"
        if not enable_easyocr:
            logger.warning("EasyOCR is disabled; OCR requests will return no detected text.")
            return

        if self.worker_mode:
            logger.info("Using isolated EasyOCR worker process.")
            return

        try:
            import easyocr
            logger.info("Initialising EasyOCR reader (English)...")
            self.reader = easyocr.Reader(['en'], gpu=False)
            logger.info("EasyOCR ready.")
        except Exception:
            logger.exception("EasyOCR could not be initialised.")

    # ── Public API ────────────────────────────────────────────────────────

    def extract(self, image: np.ndarray) -> list[str]:
        """
        Single-image extraction (legacy interface).
        Returns deduplicated list of text strings.
        """
        return self._easyocr_texts(image)

    def extract_ensemble(
        self,
        variants: dict[str, np.ndarray],
    ) -> tuple[list[str], dict[str, list[str]]]:
        """
        Run OCR on all image variants and return merged results.

        Returns:
            merged_texts  — deduplicated, ranked list of all detected strings
            per_variant   — raw OCR output per variant name (for debug logging)
        """
        per_variant: dict[str, list[str]] = {}
        all_texts: list[str] = []

        # EasyOCR is memory-intensive on Windows CPU. Keep the production
        # request path to the primary pass; additional variants remain
        # available for offline experimentation and future worker isolation.
        primary_variants = {
            name: image for name, image in variants.items()
            if name == 'enhanced'
        }
        for name, img in primary_variants.items():
            try:
                texts = self._worker_texts(img) if self.worker_mode else self._easyocr_texts(img)
                per_variant[name] = texts
                all_texts.extend(texts)
                logger.debug("Variant '%s': %d regions → %s", name, len(texts), texts)
            except Exception as exc:
                logger.warning("EasyOCR failed on variant '%s': %s", name, exc)
                per_variant[name] = []

        # ── Tesseract on binarized variant (if available) ─────────────────
        if _TESSERACT_AVAILABLE and 'binarized' in variants:
            try:
                tess_texts = self._tesseract_texts(variants['binarized'])
                per_variant['tesseract'] = tess_texts
                all_texts.extend(tess_texts)
                logger.debug("Tesseract: %d regions → %s", len(tess_texts), tess_texts)
            except Exception as exc:
                logger.warning("Tesseract failed: %s", exc)
                per_variant['tesseract'] = []

        merged = _deduplicate(all_texts)
        return merged, per_variant

    def _worker_texts(self, image: np.ndarray) -> list[str]:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            temporary_path = handle.name
        try:
            import cv2
            worker_image = image
            if image.ndim == 2:
                worker_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if not cv2.imwrite(temporary_path, worker_image):
                raise RuntimeError("Unable to prepare OCR worker image")
            environment = os.environ.copy()
            environment["PYTHONIOENCODING"] = "utf-8"
            for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                environment[variable] = "1"
            result = self._run_worker(temporary_path, environment)
            return json.loads(result.stdout)
        finally:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass

    def extract_file(self, image_path: str) -> list[str]:
        if not self.enabled:
            return []
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[variable] = "1"
        result = self._run_worker(image_path, environment)
        return json.loads(result.stdout)

    @property
    def tesseract_available(self) -> bool:
        return _TESSERACT_AVAILABLE

    def extract_tesseract(self, image: np.ndarray) -> list[str]:
        if not _TESSERACT_AVAILABLE:
            return []
        raw = pytesseract.image_to_string(
            image,
            config=r"--oem 3 --psm 6 -l eng",
            timeout=_OCR_TIMEOUT_SECONDS,
        )
        return [line.strip() for line in raw.splitlines() if line.strip()]

    @staticmethod
    def _run_worker(image_path: str, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                [sys.executable, "-m", "app.ocr_worker", image_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=_OCR_TIMEOUT_SECONDS,
                check=True,
                env=environment,
            )
        except subprocess.CalledProcessError as exc:
            details = exc.stderr.strip() or "worker exited without diagnostics"
            raise RuntimeError(f"EasyOCR worker failed: {details}") from exc

    # ── Private helpers ───────────────────────────────────────────────────

    def _easyocr_texts(self, image: np.ndarray) -> list[str]:
        """Run EasyOCR with confidence filtering."""
        if self.reader is None:
            return []
        results = self.reader.readtext(image, detail=1, paragraph=False)
        texts = []
        for (_bbox, text, conf) in results:
            text = text.strip()
            if text and conf >= _MIN_CONFIDENCE:
                texts.append(text)
        return texts

    def _tesseract_texts(self, image: np.ndarray) -> list[str]:
        """Run Tesseract PSM-6 (uniform block of text) on a binarized image."""
        config = r'--oem 3 --psm 6 -l eng'
        raw = pytesseract.image_to_string(image, config=config)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return lines
