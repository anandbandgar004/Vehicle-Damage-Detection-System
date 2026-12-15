import os

# Keep EasyOCR/Torch usable on presentation laptops with limited RAM.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("OCR_ENGINE_MODE", "easyocr")
os.environ.setdefault(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)

import uvicorn

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
