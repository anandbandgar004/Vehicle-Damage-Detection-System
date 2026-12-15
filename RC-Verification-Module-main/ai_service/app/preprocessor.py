"""
preprocessor.py — Multi-variant image preprocessor for RC OCR ensemble.

Returns multiple processed variants of the input image so the OCR engine
can run on each and vote on the best result.  Variants are tuned for
different real-world degradation types:
  - clean printed RC (default enhanced)
  - low-brightness / dark images (CLAHE)
  - blurry / low-resolution (sharpened)
  - high-contrast binarized (for Tesseract fallback)
  - deskewed (for tilted / rotated captures)
"""
from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file")
    return img


def _resize(img: np.ndarray, min_dim: int = 1000) -> np.ndarray:
    """Upscale so the shorter dimension is at least min_dim pixels."""
    h, w = img.shape[:2]
    if min(h, w) < min_dim:
        scale = min_dim / min(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_CUBIC)
    return img


def _deskew(gray: np.ndarray) -> np.ndarray:
    """
    Correct small rotation angles (±15°) using Hough line detection.
    Falls back to the original if no dominant angle is found.
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
    if lines is None:
        return gray

    angles = []
    for line in lines[:20]:          # use top-20 strongest lines
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90
        if abs(angle) < 15:          # only small skews
            angles.append(angle)

    if not angles:
        return gray

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:      # negligible — skip rotation
        return gray

    h, w = gray.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return rotated


def _clahe(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE for contrast-limited adaptive histogram equalisation."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp mask sharpening — enhances text edges."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 2.0)
    return cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold binarization — good for Tesseract."""
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    return cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8,
    )


def _high_contrast(gray: np.ndarray) -> np.ndarray:
    """Aggressive contrast stretch + sharpening for faded/low-contrast images."""
    stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return _sharpen(stretched)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ImagePreprocessor:
    """
    Produces multiple preprocessed variants of an RC image for ensemble OCR.
    """

    def process(self, image_bytes: bytes) -> np.ndarray:
        """
        Legacy single-image interface (used by main.py for the primary pass).
        Returns the 'enhanced' grayscale variant.
        """
        variants = self.process_variants(image_bytes)
        return variants['enhanced']

    def process_variants(self, image_bytes: bytes) -> dict[str, np.ndarray]:
        """
        Return a dict of named preprocessed variants.

        Keys:
          enhanced      — denoised + sharpened grayscale (primary)
          clahe         — CLAHE contrast-enhanced
          sharpened     — aggressively sharpened
          binarized     — adaptive threshold (Tesseract-friendly)
          high_contrast — normalised + sharpened
          deskewed      — rotation-corrected enhanced
        """
        img = _decode(image_bytes)
        img = _resize(img, min_dim=1000)

        # Mild colour denoising before grayscale conversion
        img = cv2.fastNlMeansDenoisingColored(
            img, None, h=7, hColor=7,
            templateWindowSize=7, searchWindowSize=21,
        )

        # Unsharp mask on colour image
        blur = cv2.GaussianBlur(img, (0, 0), 2.0)
        img = cv2.addWeighted(img, 1.5, blur, -0.5, 0)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        enhanced      = gray
        clahe_v       = _clahe(gray)
        sharpened     = _sharpen(gray)
        binarized     = _binarize(gray)
        high_contrast = _high_contrast(gray)
        deskewed      = _deskew(enhanced)

        return {
            'enhanced':      enhanced,
            'clahe':         clahe_v,
            'sharpened':     sharpened,
            'binarized':     binarized,
            'high_contrast': high_contrast,
            'deskewed':      deskewed,
        }
