import { normalizeVin, vinDistance, vinMatches } from './vinMatcher.js';

describe('VIN/chassis OCR matching', () => {
  test('normalizes case and OCR separators without changing characters', () => {
    expect(normalizeVin(' vwu8sdy/72tl-rtkasv ')).toBe('VWU8SDY72TLRTKASV');
  });

  test('treats common OCR-equivalent characters as equal', () => {
    expect(vinMatches('CSG7O1S872TLRTKASV', 'CSG7015872TLRTKASV')).toBe(true);
    expect(vinDistance('CSG7O1S872TLRTKASV', 'CSG7015872TLRTKASV')).toBe(0);
  });

  test('allows at most two OCR/edit differences', () => {
    expect(vinMatches('VWU8SDY72TLRTKASV', 'VWU8SDY72TLRTKASX')).toBe(true);
    expect(vinMatches('VWU8SDY72TLRTKASV', 'VWU8SDY72TLRTKABX')).toBe(true);
    expect(vinMatches('VWU8SDY72TLRTKASV', 'VWU8SDY72TLRTKABX', 1)).toBe(false);
  });

  test('rejects different lengths and excessive changes', () => {
    expect(vinMatches('VWU8SDY72TLRTKASV', 'VWU8SDY72TLRTKAS')).toBe(false);
    expect(vinMatches('VWU8SDY72TLRTKASV', 'XXXXXXXXXXXXXXXYY')).toBe(false);
  });
});
