"""RC dataset loader and VIN/vehicle number verification logic."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

import openpyxl

DEFAULT_RC_DATASET_PATH = (
    "RC-Verification-Module-main/RC Project/indian_rc_dataset.xlsx"
)


def normalize_vehicle_number(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def normalize_vin(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def vin_matches(user_vin: str, db_vin: str) -> bool:
    u = normalize_vin(user_vin)
    d = normalize_vin(db_vin)
    if not u or not d:
        return False
    if len(u) == 6:
        return d.endswith(u)
    return len(u) == len(d) and u == d


class RCVerifier:
    """In-memory RC vehicle lookup loaded once from indian_rc_dataset.xlsx."""

    def __init__(self, dataset_path: str = DEFAULT_RC_DATASET_PATH) -> None:
        self.dataset_path = dataset_path
        self._by_vehicle_no: Dict[str, Dict[str, Any]] = {}
        self.loaded = False
        self._load_dataset()

    def _load_dataset(self) -> None:
        if not os.path.exists(self.dataset_path):
            return
        wb = openpyxl.load_workbook(self.dataset_path, read_only=True, data_only=True)
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        headers = [str(h).strip() for h in next(rows, [])]
        if not headers:
            wb.close()
            return

        for row in rows:
            if not row or not row[0]:
                continue
            record = {
                headers[i]: (str(row[i]).strip() if row[i] is not None else "")
                for i in range(min(len(headers), len(row)))
            }
            veh_key = normalize_vehicle_number(record.get("vehicle_number", ""))
            if veh_key:
                self._by_vehicle_no[veh_key] = record
        wb.close()
        self.loaded = len(self._by_vehicle_no) > 0

    @property
    def record_count(self) -> int:
        return len(self._by_vehicle_no)

    def verify(
        self,
        vehicle_number: str,
        chassis_number: str,
        ocr_vehicle_number: Optional[str] = None,
        ocr_chassis_number: Optional[str] = None,
    ) -> Dict[str, Any]:
        norm_veh = normalize_vehicle_number(vehicle_number)
        norm_chs = normalize_vin(chassis_number)

        if not norm_veh or not norm_chs:
            raise ValueError("Vehicle registration number and chassis number are required.")
        if len(norm_chs) not in (6, 17):
            raise ValueError("Chassis number must be 17 characters or its last 6 characters.")

        discrepancies = []
        if ocr_vehicle_number and normalize_vehicle_number(ocr_vehicle_number) != norm_veh:
            discrepancies.append("vehicle_number")
        if ocr_chassis_number and not vin_matches(norm_chs, ocr_chassis_number):
            discrepancies.append("chassis_number")

        reconciliation = {
            "discrepancies": discrepancies,
            "user_input_differs_from_ocr": len(discrepancies) > 0,
            "review_required": len(discrepancies) > 0,
        }

        record = self._by_vehicle_no.get(norm_veh)
        if not record:
            return {
                "status": "NOT_FOUND",
                "verified": False,
                "message": f"Vehicle number '{norm_veh}' not found in RC database.",
                "reconciliation": reconciliation,
                "vehicle": None,
            }

        if not vin_matches(norm_chs, record.get("chassis_number", "")):
            return {
                "status": "MISMATCH",
                "verified": False,
                "message": "Chassis number does not match the registered vehicle record.",
                "reconciliation": reconciliation,
                "vehicle": None,
            }

        return {
            "status": "VERIFIED",
            "verified": True,
            "message": "RC details verified against database.",
            "reconciliation": reconciliation,
            "vehicle": record,
        }
