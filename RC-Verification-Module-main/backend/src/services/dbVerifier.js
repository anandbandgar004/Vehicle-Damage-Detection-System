import pool from '../db/connection.js';
import { normalizeVin, vinMatches } from './vinMatcher.js';

/**
 * Fields compared during verification.
 * Excludes: fuel_type, vehicle_class, registration_date, engine_number
 * (OCR cannot reliably extract those from an RC image)
 */
const VERIFIABLE_FIELDS = ['owner_name', 'brand', 'model', 'color', 'chassis_number'];
const MIN_CORROBORATING_FIELDS = Math.max(
  1,
  Number.parseInt(process.env.MIN_CORROBORATING_FIELDS || '1', 10),
);

// ---------------------------------------------------------------------------
// Normalisation helpers
// ---------------------------------------------------------------------------

/** Lowercase, collapse whitespace, strip punctuation. */
function normalise(str) {
  return String(str ?? '')
    .toLowerCase()
    .replace(/[\s\-_\.\/]+/g, ' ')
    .replace(/[^a-z0-9 ]/g, '')
    .trim();
}

/** Remove all non-alphanumeric characters and uppercase. */
function normaliseId(str) {
  return String(str ?? '').replace(/[^A-Za-z0-9]/g, '').toUpperCase();
}

function vehicleNumberCandidates(value) {
  const normalized = normaliseId(value);
  const candidates = new Set([normalized]);

  if (normalized.length === 10) {
    const chars = normalized.split('');
    for (const index of [2, 3, 6, 7, 8, 9]) {
      if (chars[index] === 'O') chars[index] = '0';
      if (chars[index] === 'S') chars[index] = '9';
    }

    for (const index of [4, 5]) {
      if (chars[index] === '0') chars[index] = 'O';
    }
    if (/^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$/.test(chars.join(''))) {
      candidates.add(chars.join(''));
    }
  }

  return [...candidates];
}

export function vehicleNumbersMatch(left, right) {
  const rightCandidates = new Set(vehicleNumberCandidates(right));
  return vehicleNumberCandidates(left).some((candidate) => rightCandidates.has(candidate));
}

/**
 * Levenshtein distance between two strings.
 * Used for fuzzy matching of OCR-extracted text fields.
 */
function levenshtein(a, b) {
  const m = a.length, n = b.length;
  const dp = Array.from({ length: m + 1 }, (_, i) =>
    Array.from({ length: n + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0))
  );
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      dp[i][j] = a[i - 1] === b[j - 1]
        ? dp[i - 1][j - 1]
        : 1 + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
    }
  }
  return dp[m][n];
}

/**
 * Returns true if two strings are "close enough" for OCR tolerance.
 *
 * Rules (in order):
 *  1. Exact match after normalisation → always match
 *  2. One is a substring of the other (handles "WRV" ≈ "WR-V") → match
 *  3. Levenshtein distance ≤ max(2, 15% of longer string length) → match
 */
function fuzzyMatch(extracted, dbValue) {
  const a = normalise(extracted);
  const b = normalise(dbValue);

  if (a === b) return true;

  // Substring check (handles model abbreviations like WRV vs WR-V)
  if (a.replace(/\s/g, '') === b.replace(/\s/g, '')) return true;
  if (a.includes(b) || b.includes(a)) return true;

  // Levenshtein tolerance
  const maxDist = Math.max(2, Math.floor(Math.max(a.length, b.length) * 0.15));
  return levenshtein(a, b) <= maxDist;
}

// ---------------------------------------------------------------------------
// Main verifier
// ---------------------------------------------------------------------------

/**
 * Verify extracted RC fields against the vehicles database.
 *
 * @param {object} extractedFields
 * @returns {Promise<{status, matched_record?, mismatched_fields?}>}
 */
export async function verify(extractedFields, { userConfirmed = false } = {}) {
  const vehicleNumber = extractedFields.vehicle_number;

  if (!vehicleNumber) {
    return { status: 'NOT_FOUND' };
  }

  // Normalise vehicle number for lookup (uppercase, no spaces/hyphens)
  const vehicleNumberCandidatesList = vehicleNumberCandidates(vehicleNumber);

  // Try exact normalised and constrained OCR-correction candidates.
  const placeholders = vehicleNumberCandidatesList.map(() => '?').join(', ');
  let [rows] = await pool.query(
    `SELECT * FROM vehicles
     WHERE UPPER(REPLACE(REPLACE(vehicle_number, " ", ""), "-", "")) IN (${placeholders})`,
    vehicleNumberCandidatesList,
  );

  if (rows.length === 0) {
    return { status: 'NOT_FOUND' };
  }

  const record = rows[0];
  const mismatchedFields = [];
  let corroboratingFields = 0;

  for (const field of VERIFIABLE_FIELDS) {
    const extracted = extractedFields[field];
    if (extracted === null || extracted === undefined) continue;
    corroboratingFields += 1;

    const dbValue = record[field];

    // Chassis number: strict normalised match (alphanumeric only)
    if (field === 'chassis_number') {
      const normalizedExtracted = normalizeVin(extracted);
      const normalizedDb = normalizeVin(dbValue);
      const chassisMatches = normalizedExtracted.length === 6
        ? normalizedDb.length >= 6
          && vinMatches(
            normalizedExtracted,
            normalizedDb.slice(-normalizedExtracted.length),
          )
        : vinMatches(normalizedExtracted, normalizedDb);
      if (!chassisMatches) {
        mismatchedFields.push(field);
      }
      continue;
    }

    // All other fields: fuzzy match
    if (!fuzzyMatch(extracted, dbValue)) {
      mismatchedFields.push(field);
    }
  }

  if (mismatchedFields.length > 0) {
    return { status: 'MISMATCH', mismatched_fields: mismatchedFields };
  }

  if (corroboratingFields < MIN_CORROBORATING_FIELDS) {
    return {
      status: 'INSUFFICIENT_DATA',
      required_fields: MIN_CORROBORATING_FIELDS,
      detected_fields: corroboratingFields,
    };
  }

  const matchedRecord = {
    vehicle_number:    record.vehicle_number,
    chassis_number:    record.chassis_number,
    engine_number:     record.engine_number,
    owner_name:        record.owner_name,
    brand:             record.brand,
    model:             record.model,
    color:             record.color,
    fuel_type:         record.fuel_type,
    vehicle_class:     record.vehicle_class,
    registration_date: record.registration_date,
  };

  return {
    status: userConfirmed ? 'USER_VERIFIED_MATCHED' : 'VERIFIED',
    matched_record: matchedRecord,
  };
}
