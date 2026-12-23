# Vehicle Damage Detection & Cost Estimation System

An end-to-end vehicle damage assessment pipeline that verifies the vehicle's Registration Certificate (RC), detects exterior damage in photos, scores its severity, estimates repair cost in Indian Rupees, and generates an insurance-style PDF report. RC verification is the required first stage of the workflow; uploaded damage photos are then cross-checked against the verified RC details before analysis.

The main application is a single FastAPI service (`api.py`) with a browser frontend (`static/index.html`). Model inference runs through ONNX Runtime, so no PyTorch or GPU is required to use the app.

---

## Features

- **Damage detection** — YOLOv8s ONNX model detects six damage classes: `dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`.
- **Severity scoring** — each detection gets a severity label (`low`, `medium`, `high`) and a score clamped to `0.3–1.0`, combining detection confidence and bounding-box area relative to the image.
- **Repair cost prediction** — a `RandomForestRegressor` predicts cost from vehicle model, affected part, and severity. A rule-based fallback handles unsupported models/parts and flat tires.
- **Multi-image analysis** — upload up to 5 photos at once, assign a body part per image, and receive a combined, de-duplicated cost summary.
- **Insurance PDF report** — downloadable A4 report with claim summary, itemized costs, annotated images, RC/owner details, and photo verification notes.
- **RC verification** — Stage 1 of every claim: upload an Indian RC document, OCR extracts the registration number and chassis number, and the values are verified against the included RC dataset. The vehicle model is then mapped to the cost model's supported list.
- **Photo-vs-RC verification** — compares license plate text and vehicle body colour in damage photos with the verified RC. Mismatches must be explicitly confirmed by the user before detection and cost estimation proceed.
- **Web UI** — dark-themed single-page interface served at `/` with image previews, annotated detection output, and the confirmation modal.

---

## Tech Stack

| Area | Tools |
|---|---|
| API & web server | FastAPI, Uvicorn, `python-multipart` |
| Damage detection | YOLOv8s exported to ONNX, ONNX Runtime, OpenCV, NumPy |
| Cost prediction | scikit-learn `RandomForestRegressor` (`1.7.2`), joblib |
| RC OCR & verification | RapidOCR (ONNX), OpenPyXL, Pillow, HSV colour analysis |
| PDF reporting | ReportLab |
| Frontend | Static HTML/CSS/JS (`static/index.html`) |
| Training & experimentation | Ultralytics YOLOv8, PyTorch, pandas, Jupyter notebooks |
| Tests | pytest, httpx |

---

## Architecture

```
Browser (static/index.html)
        │
        ▼
FastAPI (api.py)
   ├── Stage 1: RC verification
   │     POST /rc/extract   → RapidOCR + field parser
   │     POST /rc/verify    → lookup in indian_rc_dataset.xlsx
   │     POST /rc/check-photos → plate OCR + HSV colour check
   │
   ├── Stage 2: Damage analysis
   │     POST /predict / POST /predict-batch
   │        image → letterbox preprocess → YOLOv8s ONNX
   │        → NMS → severity → part resolution → cost model
   │
   └── Stage 3: Reporting
         POST /report/pdf → annotated images + cost table → PDF
```

### Pipeline details

1. **Preprocessing** — images are letterbox-resized to `640×640`, converted BGR→RGB, and normalized to `float32` in `[0, 1]`.
2. **Inference** — the ONNX model outputs `(1, 10, 8400)`: 4 box coordinates plus 6 class scores. Boxes are scaled back to the original image size, filtered by confidence, and de-duplicated with IoU-based NMS.
3. **Severity** — `raw = confidence × 0.7 + bbox_area_ratio × 0.3`; thresholds map to `low` (< 0.25), `medium` (< 0.60), `high` (≥ 0.60). The score is clamped to `[0.3, 1.0]` for the cost model.
4. **Part resolution** — `glass_shatter` maps to `windshield`, `lamp_broken` to `headlight`, and `tire_flat` to `tire`. Other damage uses the part selected by the user, defaulting to `front_bumper`.
5. **Cost prediction** — known `(vehicle_model, part)` pairs use the ML model; unsupported combinations and `tire_flat` fall back to rule-based costs scaled by severity.

### Supported cost-model values

- **Vehicle models (21):** `alto`, `amaze`, `baleno`, `brezza`, `city`, `creta`, `dzire`, `grand i10`, `harrier`, `i20`, `nexon`, `punch`, `safari`, `scorpio`, `swift`, `thar`, `tiago`, `venue`, `verna`, `wr-v`, `xuv700`
- **Parts (10):** `fender`, `front_bumper`, `headlight`, `hood`, `left_door`, `rear_bumper`, `right_door`, `side_mirror`, `taillight`, `windshield`

RC model names are normalized before lookup (brand prefixes such as `Maruti Suzuki` are stripped and aliases like `swift dzire` → `dzire` are applied).

---

## Project Structure

```
.
├── api.py                      # Main FastAPI app (models, endpoints, PDF builder)
├── static/index.html           # Browser frontend
├── rc_integration/             # RC OCR, dataset verifier, photo-vs-RC checks
│   ├── ocr.py
│   ├── verifier.py
│   └── photo_verifier.py
├── cost_model/                 # Cost model artifacts and training/frontend assets
│   ├── cost_model.pkl
│   ├── model_encoder.pkl
│   ├── part_encoder.pkl
│   ├── cost_model.py           # Training script for the cost model
│   └── vehicle_damage_dataset - converted.xlsx
├── runs/detect/runs/train/damage_detect_v2/weights/
│   ├── best.onnx               # YOLOv8s damage detection model (used by api.py)
│   └── best.pt / last.pt       # PyTorch checkpoints
├── sample_vehicles/            # Sample vehicle images
├── test_6classes/              # Sample images for each damage class
├── tests/test_api.py           # API/unit/integration tests
├── analysis_results/           # Saved analysis reports and visualizations
├── RC-Verification-Module-main/ # Standalone Node/React/Python RC verification module
├── requirements-fastapi.txt    # Dependencies for the FastAPI app
├── requirements.txt            # Dependencies for training/experimentation
├── FASTAPI_WEB_APP_GUIDE.md    # Build checklist and implementation notes
├── Vehicle_Damage_Detection_2.ipynb       # Training notebook
└── Vehicle_Damage_Detection_2_4_2026.ipynb
```

Other Python scripts (`app.py`, `app1.py`, `damage_detector.py`, `vehicle_damage_system.py`, `train_*.py`, `prepare_*.py`, `inference*.py`, `analyze_*.py`, etc.) are earlier Streamlit prototypes, training, dataset-preparation, and experimentation utilities. `Vehicle Damage Detection app/` is a standalone Streamlit app; `RC-Verification-Module-main/` is the original standalone RC verification project that the integrated `rc_integration/` package replaces for the main app.

---

## Getting Started

### Prerequisites

- Python 3.13 (3.11+ should work)
- Required model artifacts present in the repo:
  - `runs/detect/runs/train/damage_detect_v2/weights/best.onnx` (or `best.onnx` at the repo root)
  - `cost_model/cost_model.pkl`, `cost_model/model_encoder.pkl`, `cost_model/part_encoder.pkl`
- Only for RC verification: `RC-Verification-Module-main/RC Project/indian_rc_dataset.xlsx` (included) and `rapidocr-onnxruntime` (in the requirements file) — required for the RC verification stage

### Setup

```powershell
# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements-fastapi.txt
```

### Run the server

```powershell
uvicorn api:app --reload
```

Then open <http://127.0.0.1:8000/> for the web UI. Interactive API docs are available at <http://127.0.0.1:8000/docs>.

Models are loaded once at startup via the FastAPI lifespan hook. If the ONNX model or cost model files are missing, `/health` reports `degraded` and the prediction endpoints return `503`.

### Run tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web frontend |
| `GET` | `/health` | Service status and whether the ONNX model, cost model, and RC dataset are loaded |
| `GET` | `/metadata` | Supported damage classes, vehicle models, parts, and max images per batch |
| `POST` | `/predict` | Single-image detection, severity, and cost estimate |
| `POST` | `/predict-batch` | Up to 5 images with per-image parts, RC details, and combined analysis |
| `POST` | `/report/pdf` | Runs batch analysis and returns an insurance-style PDF |
| `POST` | `/rc/extract` | Extracts RC fields from an RC image using OCR |
| `POST` | `/rc/verify` | Verifies registration/chassis numbers against the RC dataset |
| `POST` | `/rc/check-photos` | Pre-checks damage photos (plate + colour) against verified RC details |

### `POST /predict` (multipart/form-data)

| Field | Type | Default | Notes |
|---|---|---|---|
| `image` | file | required | JPEG/PNG/WEBP |
| `vehicle_model` | text | `swift` | Any supported model or free text (falls back to rules) |
| `part` | text | — | Affected part; overridden for auto-mapped damage classes |
| `conf_threshold` | float | `0.25` | In `(0, 1]` |
| `iou_threshold` | float | `0.45` | In `(0, 1]` |

Returns image shape, detection count, per-detection details (class, confidence, bbox, severity, resolved part, cost estimate and breakdown), and `total_estimated_cost`.

### `POST /predict-batch` (multipart/form-data)

Accepts repeated `images` files (max 5) and repeated `parts` values aligned by position, plus `vehicle_model`, `conf_threshold`, `iou_threshold`, and verified RC fields (`rc_vehicle_number`, `rc_color`, `user_override_confirmed`). Returns per-image results, combined severity distribution, damage counts, de-duplicated itemized costs, and `photo_verification`.

### `POST /report/pdf` (multipart/form-data)

Same image/batch inputs as `/predict-batch`, plus `claim_number`, `owner_name`, `vehicle_number`, `chassis_number`, `rc_verified`, `rc_color`, and `user_override_confirmed`. Returns `application/pdf` with summary KPIs, an itemized cost table, annotated images, verified RC details, and photo-check notes.

### `POST /rc/extract` and `POST /rc/verify`

- `/rc/extract` takes an `image` file and returns extracted fields such as `vehicle_number`, `chassis_number`, `owner_name`, `brand`, `model`, `color`, and `cost_model_vehicle`.
- `/rc/verify` takes `vehicle_number` and `chassis_number` (chassis may be the full value or last 6 characters), plus optional OCR values for discrepancy detection. It returns verification status, dataset record details, and `cost_model_vehicle`.

### `POST /rc/check-photos`

Accepts up to 5 `images`, `parts`, verified `rc_vehicle_number`, and `rc_color`. Returns a photo verification summary (`VERIFIED`, `PARTIAL_MATCH`, `REVIEW_REQUIRED`, or `SKIPPED` if no RC details were supplied). `REVIEW_REQUIRED` triggers the confirmation modal in the UI; analysis proceeds only after the user explicitly allows the override.

---

## Training the Models

The damage detection model was trained with Ultralytics YOLOv8 with the datasets and scripts in this repo:

- `Vehicle_Damage_Detection_2.ipynb` / `Vehicle_Damage_Detection_2_4_2026.ipynb` — current training and export workflow (6-class model, ONNX export)
- `yolov8_6classes.yaml` — 6-class dataset config
- `train_6classes.py`, `train_fixed.py`, `train_model.py` — training entry points
- `prepare_dataset_6classes.py`, `prepare_dataset.py`, `simple_prepare.py` — dataset preparation helpers
- `analyze_6classes.py`, `analyze_custom.py` — evaluation helpers

To retrain the cost model:

```powershell
cd cost_model
python cost_model.py
```

This reads `vehicle_damage_dataset - converted.xlsx`, adds a random severity feature, and saves `cost_model.pkl`, `model_encoder.pkl`, and `part_encoder.pkl`. Keep the installed scikit-learn version aligned with the one used to train the pickles (`1.7.2`) to avoid version warnings.

Training dependencies are in `requirements.txt` (includes PyTorch and Ultralytics). They are not needed to run the FastAPI service.

---

## Standalone RC Verification Module

`RC-Verification-Module-main/` is a separate full-stack project (React frontend on port 3000, Express backend on port 5000, FastAPI OCR service on port 8000, MySQL database). It is kept as a reference implementation. The main app does not depend on Node.js or MySQL; it uses `rc_integration/` with RapidOCR and the Excel dataset directly. See `RC-Verification-Module-main/README.md` for running that module on its own.

---

## Notes and Limitations

- The severity value fed to the cost model includes a synthetic `severity` feature from training, so cost estimates are approximations meant for demonstration and academic use, not real repair quotes.
- The OCR parser is tuned for Indian RC templates similar to the included sample images; very different layouts may return incomplete fields rather than guessed values.
- Photo-vs-RC colour matching uses HSV classification and tolerates close colour pairs (`Grey`/`Silver`, `White`/`Silver`). Plate/colour mismatches require explicit user confirmation before analysis continues.
- Legacy scripts and duplicate model copies exist in the repo from earlier iterations; `api.py` and `static/index.html` are the maintained application entry points.
