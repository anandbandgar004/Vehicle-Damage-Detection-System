"""Unit and integration tests for the Vehicle Damage Detection & Cost Prediction FastAPI app."""
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import api  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_index_serves_html(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Vehicle Damage Detection" in resp.text


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["onnx_loaded"] is True
    assert data["cost_model_loaded"] is True


def test_metadata_endpoint(client: TestClient):
    resp = client.get("/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["damage_classes"] == api.DAMAGE_CLASSES
    assert len(data["vehicle_models"]) == 21
    assert len(data["parts"]) == 10
    assert "swift" in data["vehicle_models"]
    assert "front_bumper" in data["parts"]


def test_preprocess_image_shape_and_range():
    dummy_bgr = np.full((300, 500, 3), 128, dtype=np.uint8)
    tensor, scale, orig_shape = api.preprocess_image(dummy_bgr, img_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert orig_shape == (300, 500)
    assert pytest.approx(scale, rel=1e-4) == 640 / 500


def test_postprocess_yolov8_onnx_nms_and_bounds():
    # Synthetic (1, 10, 2) output: 2 overlapping 'dent' boxes (class_id=0)
    output = np.zeros((1, 10, 2), dtype=np.float32)
    # Box 0: cx=320, cy=320, w=100, h=100, dent score=0.9
    output[0, :4, 0] = [320, 320, 100, 100]
    output[0, 4, 0] = 0.9
    # Box 1: heavily overlapping, lower score=0.7 -> should be suppressed by NMS
    output[0, :4, 1] = [322, 322, 100, 100]
    output[0, 4, 1] = 0.7

    dets = api.postprocess_yolov8_onnx(
        output, orig_shape=(640, 640), scale=1.0, conf_threshold=0.25, iou_threshold=0.45
    )
    assert len(dets) == 1
    assert dets[0]["class_name"] == "dent"
    assert dets[0]["confidence"] == pytest.approx(0.9, abs=1e-3)
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert 0 <= x1 < x2 <= 640
    assert 0 <= y1 < y2 <= 640


def test_calculate_severity_clamping():
    label_low, score_low = api.calculate_severity(0.1, [0, 0, 10, 10], (1000, 1000))
    assert label_low == "low"
    assert 0.3 <= score_low <= 1.0

    label_high, score_high = api.calculate_severity(0.95, [0, 0, 800, 800], (1000, 1000))
    assert label_high == "high"
    assert 0.3 <= score_high <= 1.0


def test_predict_cost_ml_and_fallbacks(client: TestClient):
    # Ensure lifespan loaded models
    cm = api.model_state["cost_model"]
    me = api.model_state["model_encoder"]
    pe = api.model_state["part_encoder"]

    # Known model & part -> ML model
    res_ml = api.predict_cost("dent", "high", 0.75, "swift", "front_bumper", cm, me, pe)
    assert res_ml["method"] == "ml_model"
    assert res_ml["total_cost"] > 0

    # Auto-mapped glass_shatter -> windshield
    part_glass = api.resolve_part("glass_shatter", None)
    assert part_glass == "windshield"
    res_glass = api.predict_cost("glass_shatter", "high", 0.8, "creta", part_glass, cm, me, pe)
    assert res_glass["method"] == "ml_model"

    # Auto-mapped lamp_broken -> headlight
    assert api.resolve_part("lamp_broken", None) == "headlight"
    assert api.resolve_part("lamp_broken", "taillight") == "taillight"

    # tire_flat -> rule_based fallback
    part_tire = api.resolve_part("tire_flat", None)
    res_tire = api.predict_cost("tire_flat", "medium", 0.5, "swift", part_tire, cm, me, pe)
    assert res_tire["method"] == "rule_based"
    assert res_tire["total_cost"] > 0

    # Unseen vehicle model -> rule_based fallback
    res_unknown = api.predict_cost("dent", "medium", 0.5, "unknown_car_xyz", "front_bumper", cm, me, pe)
    assert res_unknown["method"] == "rule_based"


def test_predict_endpoint_sample_image(client: TestClient):
    sample_path = ROOT_DIR / "sample_vehicles" / "000018.jpg"
    assert sample_path.exists()
    with open(sample_path, "rb") as f:
        resp = client.post(
            "/predict",
            files={"image": ("000018.jpg", f, "image/jpeg")},
            data={"vehicle_model": "swift", "part": "left_door"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["vehicle_model"] == "swift"
    assert data["num_detections"] >= 1
    assert data["total_estimated_cost"] > 0
    first_det = data["detections"][0]
    assert first_det["cost_estimate"]["method"] in {"ml_model", "rule_based"}


def test_predict_endpoint_blank_image_zero_detections(client: TestClient):
    blank = np.full((640, 640, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    resp = client.post(
        "/predict",
        files={"image": ("blank.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        data={"vehicle_model": "swift"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_detections"] == 0
    assert data["detections"] == []
    assert data["total_estimated_cost"] == 0.0


def test_predict_endpoint_invalid_image(client: TestClient):
    resp = client.post(
        "/predict",
        files={"image": ("not_an_image.txt", io.BytesIO(b"hello world"), "text/plain")},
        data={"vehicle_model": "swift"},
    )
    assert resp.status_code == 400


def test_predict_batch_valid_and_per_image_parts(client: TestClient):
    sample1 = ROOT_DIR / "sample_vehicles" / "000018.jpg"
    sample2 = ROOT_DIR / "sample_vehicles" / "000019.jpg"
    assert sample1.exists() and sample2.exists()

    with open(sample1, "rb") as f1, open(sample2, "rb") as f2:
        resp = client.post(
            "/predict-batch",
            files=[
                ("images", ("000018.jpg", f1, "image/jpeg")),
                ("images", ("000019.jpg", f2, "image/jpeg")),
            ],
            data={
                "vehicle_model": "swift",
                "parts": ["left_door", "front_bumper"],
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_images"] == 2
    assert len(data["per_image"]) == 2
    assert data["per_image"][0]["requested_part"] == "left_door"
    assert data["per_image"][1]["requested_part"] == "front_bumper"
    assert data["total_estimated_cost"] <= data["raw_total_cost"]


def test_predict_batch_rejects_more_than_5_images(client: TestClient):
    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    img_bytes = buf.tobytes()

    files = [
        ("images", (f"img_{i}.jpg", io.BytesIO(img_bytes), "image/jpeg"))
        for i in range(6)
    ]
    resp = client.post("/predict-batch", files=files, data={"vehicle_model": "swift"})
    assert resp.status_code == 400
    assert "Maximum 5 images" in resp.json()["detail"]


def test_report_pdf_endpoint(client: TestClient):
    sample1 = ROOT_DIR / "sample_vehicles" / "000018.jpg"
    with open(sample1, "rb") as f1:
        resp = client.post(
            "/report/pdf",
            files=[("images", ("000018.jpg", f1, "image/jpeg"))],
            data={
                "vehicle_model": "swift",
                "parts": "left_door",
                "owner_name": "Test Owner",
                "claim_number": "CLM-TEST-001",
                "vehicle_number": "KA20RV2558",
                "chassis_number": "PRST73JCEWTCJ1VZP",
                "rc_verified": "true",
            },
        )
    assert resp.status_code == 200
    assert "application/pdf" in resp.headers.get("content-type", "")
    assert resp.content.startswith(b"%PDF")


def test_normalize_vehicle_model(client: TestClient):
    me = api.model_state["model_encoder"]
    assert api.normalize_vehicle_model("Maruti Suzuki Swift Dzire", me) == "dzire"
    assert api.normalize_vehicle_model("Hyundai Grand i-10", me) == "grand i10"
    assert api.normalize_vehicle_model("Honda Amaze", me) == "amaze"


def test_rc_extract_endpoint(client: TestClient):
    rc_img = ROOT_DIR / "RC-Verification-Module-main" / "RC Project" / "rc_images" / "rc_0.png"
    assert rc_img.exists()
    with open(rc_img, "rb") as f:
        resp = client.post("/rc/extract", files={"image": ("rc_0.png", f, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ocr_status"] == "SUCCESS"
    fields = data["extracted_fields"]
    assert fields["vehicle_number"] == "KA20RV2558"
    assert fields["chassis_number"] == "PRST73JCEWTCJ1VZP"
    assert fields["cost_model_vehicle"] == "amaze"


def test_rc_verify_endpoint_cases(client: TestClient):
    # Exact match
    r_ok = client.post(
        "/rc/verify",
        data={"vehicle_number": "KA20RV2558", "chassis_number": "PRST73JCEWTCJ1VZP"},
    )
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["status"] == "VERIFIED"
    assert d_ok["verified"] is True
    assert d_ok["cost_model_vehicle"] == "amaze"

    # Last-6 chassis match + OCR discrepancy warning
    r_last6 = client.post(
        "/rc/verify",
        data={
            "vehicle_number": "KA20RV2558",
            "chassis_number": "CJ1VZP",
            "ocr_vehicle_number": "KA20RV2558",
            "ocr_chassis_number": "WRONG123456789012",
        },
    )
    assert r_last6.status_code == 200
    d_last6 = r_last6.json()
    assert d_last6["status"] == "VERIFIED"
    assert d_last6["reconciliation"]["user_input_differs_from_ocr"] is True

    # Mismatch
    r_mis = client.post(
        "/rc/verify",
        data={"vehicle_number": "KA20RV2558", "chassis_number": "XXXXXX"},
    )
    assert r_mis.status_code == 200
    assert r_mis.json()["status"] == "MISMATCH"

    # Not found
    r_nf = client.post(
        "/rc/verify",
        data={"vehicle_number": "XX00XX0000", "chassis_number": "123456"},
    )
    assert r_nf.status_code == 200
    assert r_nf.json()["status"] == "NOT_FOUND"


def test_photo_verification_unit_and_non_blocking(client: TestClient):
    from rc_integration import detect_dominant_vehicle_color, verify_photos_against_rc

    # 1. Dominant HSV color detection on synthetic red & white images
    red_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    red_bgr[:, :] = (0, 0, 220)
    assert detect_dominant_vehicle_color(red_bgr) == "Red"

    white_bgr = np.full((200, 200, 3), 240, dtype=np.uint8)
    assert detect_dominant_vehicle_color(white_bgr) == "White"

    # 2. Skipped when no RC details supplied
    skipped = verify_photos_against_rc(
        [("img.jpg", red_bgr, "front_bumper")],
        [{"detections": [{"class_name": "dent"}]}],
    )
    assert skipped["status"] == "SKIPPED"
    assert skipped["review_required"] is False

    # 3. Non-body damage skips color check
    non_body = verify_photos_against_rc(
        [("tire.jpg", red_bgr, "tire")],
        [{"detections": [{"class_name": "tire_flat"}]}],
        rc_vehicle_number=None,
        rc_color="White",
    )
    assert non_body["color_mismatches"] == []

    # 4. Synthetic plate image matches rc_vehicle_number via RapidOCR
    plate_img = np.full((240, 640, 3), 245, dtype=np.uint8)
    cv2.putText(
        plate_img,
        "KA20RV2558",
        (60, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (10, 10, 10),
        4,
        cv2.LINE_AA,
    )
    matched = verify_photos_against_rc(
        [("plate.jpg", plate_img, "front_bumper")],
        [{"detections": [{"class_name": "dent"}]}],
        rc_vehicle_number="KA20RV2558",
        rc_color="White",
    )
    assert matched["plate_matched"] is True
    assert matched["status"] == "VERIFIED"

    # 5. /predict-batch with mismatched RC details still returns 200 + detections + cost
    sample1 = ROOT_DIR / "sample_vehicles" / "000018.jpg"
    with open(sample1, "rb") as f1:
        resp = client.post(
            "/predict-batch",
            files=[("images", ("000018.jpg", f1, "image/jpeg"))],
            data={
                "vehicle_model": "amaze",
                "parts": "left_door",
                "rc_vehicle_number": "ZZ99ZZ9999",
                "rc_color": "Orange",
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_detections"] if "num_detections" in data else data["total_detections"] >= 1
    assert data["total_estimated_cost"] > 0
    assert data["photo_verification"]["review_required"] is True
    assert len(data["photo_verification"]["warnings"]) >= 1


def test_rc_check_photos_and_user_override(client: TestClient):
    sample1 = ROOT_DIR / "sample_vehicles" / "000018.jpg"
    with open(sample1, "rb") as f1:
        pre = client.post(
            "/rc/check-photos",
            files=[("images", ("000018.jpg", f1, "image/jpeg"))],
            data={
                "parts": "left_door",
                "rc_vehicle_number": "KA20RV2558",
                "rc_color": "Orange",
            },
        )
    assert pre.status_code == 200
    pre_data = pre.json()
    assert pre_data["review_required"] is True
    assert len(pre_data["warnings"]) >= 1

    # Proceed with user_override_confirmed=true -> batch & PDF still include warnings + override
    with open(sample1, "rb") as f1:
        batch = client.post(
            "/predict-batch",
            files=[("images", ("000018.jpg", f1, "image/jpeg"))],
            data={
                "vehicle_model": "amaze",
                "parts": "left_door",
                "rc_vehicle_number": "KA20RV2558",
                "rc_color": "Orange",
                "user_override_confirmed": "true",
            },
        )
    assert batch.status_code == 200
    b_data = batch.json()
    assert b_data["photo_verification"]["user_override_confirmed"] is True
    assert b_data["photo_verification"]["review_required"] is True

    with open(sample1, "rb") as f1:
        pdf = client.post(
            "/report/pdf",
            files=[("images", ("000018.jpg", f1, "image/jpeg"))],
            data={
                "vehicle_model": "amaze",
                "parts": "left_door",
                "owner_name": "Pooja Pawar",
                "vehicle_number": "KA20RV2558",
                "chassis_number": "PRST73JCEWTCJ1VZP",
                "rc_verified": "true",
                "rc_color": "Orange",
                "user_override_confirmed": "true",
            },
        )
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF")

