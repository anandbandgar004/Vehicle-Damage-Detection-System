from __future__ import annotations

import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import easyocr
import cv2
import numpy as np


def main() -> None:
    if len(sys.argv) != 2:
        raise ValueError("Expected one image path")

    image_bytes = open(sys.argv[1], "rb").read()
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image")

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    texts = reader.readtext(image, detail=1, paragraph=False)
    print(json.dumps([text.strip() for _, text, confidence in texts if text.strip() and confidence >= 0.2]))


if __name__ == "__main__":
    main()
