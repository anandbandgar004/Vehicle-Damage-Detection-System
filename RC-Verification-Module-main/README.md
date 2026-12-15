# RC Verification System

This project accepts an RC image, extracts registration fields with OCR, and
checks the extracted values against a MySQL vehicle database.

## Services

- `frontend`: React application on port `3000`
- `backend`: Express API on port `5000`
- `ai_service`: FastAPI OCR service on port `8000`
- MySQL database: `rc_verification`

## Run locally

1. Create the database:

   ```powershell
   mysql -u root -p < .\backend\src\db\seed.sql
   ```

2. Copy `.env.example` to `.env` in `backend`, then set the local database
   credentials. Do not commit `.env`.

3. Install Python dependencies and run the OCR service:

   ```powershell
   Set-Location .\ai_service
   pip install -r requirements.txt
   python .\run.py
   ```

   EasyOCR runs in an isolated worker process to protect the API from native
   Torch/OpenBLAS crashes. The service uses Tesseract as a lightweight
   fallback when EasyOCR fails or returns too few validated fields. Install
   the Tesseract executable separately and set `TESSERACT_CMD` when it is not
   on `PATH`. The `/health` endpoint reports both engine states.

   If the machine cannot run either OCR engine, use the stable API-only mode:

   ```powershell
   $env:OCR_ENGINE_MODE="disabled"
   python .\run.py
   ```

   In that mode the API and image validation remain available, but OCR
   responses intentionally report `NO_TEXT_DETECTED`; it does not fabricate
   extracted values. Uploaded files are temporary and are deleted after
   processing.

4. Run the backend in another terminal:

   ```powershell
   Set-Location .\backend
   npm install
   npm start
   ```

5. Run the frontend in another terminal:

   ```powershell
   Set-Location .\frontend
   npm install
   npm start
   ```

The frontend uses `REACT_APP_API_URL` from `frontend/.env`, defaulting to
`http://localhost:5000`.

## Hybrid verification flow

The RC workflow first reads the image with OCR, then shows the detected
registration and chassis identifiers in editable fields. Both values are
required before final verification; the chassis accepts either the full value
or its last six characters. The final database lookup uses the
user-confirmed values, while the response records whether they differ from
OCR. A difference displays a review warning, and values that do not match an
existing database record cannot produce a successful verification status.

## Validation

```powershell
Set-Location .\ai_service
pytest

Set-Location ..\backend
npm test

Set-Location ..\frontend
npm run build
```

The OCR parser supports the included generated RC template and uses label
patterns, validation, and field-level voting for similar RC layouts. Real-world
documents with substantially different layouts still require additional
training data and parser rules. The service will return incomplete fields
explicitly rather than inventing values.
