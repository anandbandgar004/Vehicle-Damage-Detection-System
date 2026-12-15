/**
 * Normalize a VIN/chassis value for comparison.
 *
 * Separators are removed because OCR may insert spaces, slashes, or hyphens.
 * Ambiguous OCR characters are not destructively rewritten here: letters such
 * as S can be valid VIN characters, so equivalence is handled by vinMatches.
 */
export function normalizeVin(value) {
  return String(value ?? '')
    .replace(/[^A-Za-z0-9]/g, '')
    .toUpperCase();
}

const OCR_EQUIVALENTS = new Set([
  '0O',
  '1IL',
  '5S',
]);

function equivalentCharacters(left, right) {
  if (left === right) return true;
  return [...OCR_EQUIVALENTS].some(
    (group) => group.includes(left) && group.includes(right),
  );
}

/**
 * Calculate OCR-aware Levenshtein distance.
 *
 * Visually ambiguous substitutions have zero cost; insertions, deletions, and
 * unrelated substitutions retain their normal edit cost.
 */
export function vinDistance(leftValue, rightValue) {
  const left = normalizeVin(leftValue);
  const right = normalizeVin(rightValue);
  const previous = Array.from({ length: right.length + 1 }, (_, index) => index);

  for (let row = 1; row <= left.length; row += 1) {
    const current = [row];
    for (let column = 1; column <= right.length; column += 1) {
      const substitutionCost = equivalentCharacters(left[row - 1], right[column - 1])
        ? 0
        : 1;
      current[column] = Math.min(
        current[column - 1] + 1,
        previous[column] + 1,
        previous[column - 1] + substitutionCost,
      );
    }
    for (let column = 0; column <= right.length; column += 1) {
      previous[column] = current[column];
    }
  }

  return previous[right.length];
}

/**
 * Match chassis values with strict length and a small OCR-only tolerance.
 *
 * A maximum distance of two handles multiple independent OCR confusions while
 * preventing a short or substantially different chassis value from matching.
 */
export function vinMatches(leftValue, rightValue, maxDistance = 2) {
  const left = normalizeVin(leftValue);
  const right = normalizeVin(rightValue);

  if (!left || !right || left.length !== right.length) return false;
  return vinDistance(left, right) <= maxDistance;
}
