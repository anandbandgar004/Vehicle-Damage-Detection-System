import fs from 'fs';
import { Router } from 'express';
import multer from 'multer';

import upload from '../middleware/upload.js';
import { extractFields, AiServiceError, AiServiceUnavailableError } from '../services/aiService.js';
import { verify, vehicleNumbersMatch } from '../services/dbVerifier.js';
import { normalizeVin, vinMatches } from '../services/vinMatcher.js';

const router = Router();

function parseUserIdentifiers(body) {
  const vehicleNumber = String(body.vehicle_number || '').trim();
  const chassisNumber = String(body.chassis_number || '').trim();
  if (!vehicleNumber || !chassisNumber) {
    return {
      error: 'Vehicle registration number and chassis number are required',
    };
  }

  const compactChassis = chassisNumber.replace(/[^A-Za-z0-9]/g, '');
  if (compactChassis.length !== 6 && compactChassis.length !== 17) {
    return { error: 'Chassis number must be 17 characters or its last 6 characters' };
  }
  return {
    fields: {
      vehicle_number: vehicleNumber,
      chassis_number: chassisNumber,
    },
  };
}

function identifiersMatch(field, userValue, ocrValue) {
  if (!ocrValue) return true;
  if (field === 'vehicle_number') return vehicleNumbersMatch(userValue, ocrValue);
  const user = normalizeVin(userValue);
  const ocr = normalizeVin(ocrValue);
  return user.length === 6
    ? ocr.endsWith(user)
    : user.length === ocr.length && vinMatches(user, ocr);
}

function buildReconciliation(userFields, ocrFields) {
  const discrepancies = ['vehicle_number', 'chassis_number']
    .filter((field) => ocrFields[field] && !identifiersMatch(field, userFields[field], ocrFields[field]));
  return {
    discrepancies,
    user_input_differs_from_ocr: discrepancies.length > 0,
    review_required: discrepancies.length > 0,
    security_risk: false,
  };
}

/**
 * Safely delete a temp file. Errors are logged but never thrown —
 * cleanup must not mask the real response.
 */
function deleteTempFile(filePath) {
  if (!filePath) return;
  fs.unlink(filePath, (err) => {
    if (err) console.error(`Failed to delete temp file ${filePath}:`, err.message);
  });
}

/**
 * POST /api/rc/upload
 *
 * Accepts a multipart/form-data request with field name `rc_image`.
 * Forwards the image to the AI service, verifies extracted fields against
 * the database, and returns a structured JSON response.
 */
router.post('/upload', (req, res, next) => {
  // Run Multer as a callback so we can intercept its errors cleanly
  upload.single('rc_image')(req, res, async (multerErr) => {
    // ── Multer error handling ──────────────────────────────────────────────
    if (multerErr instanceof multer.MulterError) {
      if (multerErr.code === 'LIMIT_FILE_SIZE') {
        return res.status(413).json({ error: 'File too large. Maximum size is 5 MB' });
      }
      return res.status(400).json({ error: multerErr.message });
    }

    if (multerErr) {
      return next(multerErr);
    }

    // ── No file attached or file was rejected by fileFilter ───────────────
    if (!req.file) {
      // If a file was sent but rejected by fileFilter, req.file is undefined
      // and no MulterError is thrown — detect by checking Content-Type header
      const contentType = req.headers['content-type'] || '';
      if (contentType.includes('multipart/form-data')) {
        return res.status(415).json({ error: 'Unsupported file type' });
      }
      return res.status(400).json({ error: 'No RC image provided' });
    }

    const filePath = req.file.path;

    try {
      // ── Step 1: Forward image to AI service ───────────────────────────
      const aiResponse = await extractFields(filePath);
      const { extracted_fields, raw_text, ocr_status } = aiResponse;
      const userInput = parseUserIdentifiers(req.body);
      if (userInput.error) {
        return res.status(400).json({ error: userInput.error });
      }
      const confirmedFields = {
        ...extracted_fields,
        ...userInput.fields,
      };
      const reconciliation = buildReconciliation(userInput.fields, extracted_fields);

      // ── Step 2: Short-circuit if no text was detected ─────────────────
      if (ocr_status === 'NO_TEXT_DETECTED') {
        return res.status(200).json({
          extracted_fields: {},
          raw_text: [],
          ocr_status: 'NO_TEXT_DETECTED',
          verification: { status: 'NOT_FOUND' },
        });
      }

      // ── Step 3: Verify extracted fields against the database ──────────
      const verification = await verify(confirmedFields, { userConfirmed: true });
      const securityRisk = reconciliation.discrepancies.length > 0
        && verification.status === 'NOT_FOUND';
      reconciliation.security_risk = securityRisk;
      reconciliation.review_required = reconciliation.review_required || securityRisk;

      return res.status(200).json({
        extracted_fields: confirmedFields,
        ocr_extracted_fields: extracted_fields,
        user_confirmed_fields: userInput.fields,
        raw_text,
        ocr_status,
        verification,
        reconciliation,
      });

    } catch (err) {
      if (err instanceof AiServiceError) {
        return res.status(502).json({
          error: 'AI service error',
          details: err.data,
        });

      }
      if (err instanceof AiServiceUnavailableError) {
        return res.status(503).json({ error: 'AI service unavailable' });
      }
      // Unexpected errors → global error middleware
      return next(err);
    } finally {
      // ── Always clean up the temp file ─────────────────────────────────
      deleteTempFile(filePath);
    }
  });
});

router.post('/extract', (req, res, next) => {
  upload.single('rc_image')(req, res, async (multerErr) => {
    if (multerErr instanceof multer.MulterError) {
      return res.status(multerErr.code === 'LIMIT_FILE_SIZE' ? 413 : 400).json({
        error: multerErr.code === 'LIMIT_FILE_SIZE'
          ? 'File too large. Maximum size is 5 MB'
          : multerErr.message,
      });
    }
    if (multerErr) return next(multerErr);
    if (!req.file) return res.status(400).json({ error: 'No RC image provided' });

    const filePath = req.file.path;
    try {
      const aiResponse = await extractFields(filePath);
      return res.status(200).json(aiResponse);
    } catch (err) {
      if (err instanceof AiServiceError) {
        return res.status(502).json({ error: 'AI service error', details: err.data });
      }
      if (err instanceof AiServiceUnavailableError) {
        return res.status(503).json({ error: 'AI service unavailable' });
      }
      return next(err);
    } finally {
      deleteTempFile(filePath);
    }
  });
});

export default router;
