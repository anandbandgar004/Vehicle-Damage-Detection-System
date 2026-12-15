"""
rc_parser.py — RC field extractor tuned to the exact dataset and template.

Template labels (from rc_template.html):
  Vehicle No:  Owner:  Brand:  Model:  Color:  Chassis:

Dataset values (from indian_rc_dataset.xlsx):
  brands : Honda, Hyundai, Kia, Mahindra, Maruti Suzuki, Tata, Toyota
  models : Sonet, Seltos, City, Amaze, WR-V, Scorpio, Fortuner, Carens,
           Innova, Urban Cruiser, Bolero, Punch, XUV700, Glanza, Altroz,
           XUV300, Tiago, Nexon, Harrier, Creta, Verna, Venue, Brezza,
           Ertiga, Ciaz, Baleno, Swift, Swift Dzire, WagonR, Alto, i10, i20,
           Alcazar
  colors : Black, Blue, Grey, Orange, Red, Silver, White
  vehicle_number: usually 10 chars — XX##XX####. The parser also accepts
                   synthetic OCR values with a longer alphabetic prefix.
  chassis_number: always 17 alphanumeric chars

Extraction strategy:
  1. Label-based line matching  (highest accuracy — uses exact template labels)
  2. Label-based joined-text fallback (handles OCR label noise like "Brando:")
  3. Heuristic / lookup-table matching (no labels needed)
"""
from __future__ import annotations

import re
from collections import Counter

# ---------------------------------------------------------------------------
# Ground-truth lookup tables from the real dataset
# ---------------------------------------------------------------------------
KNOWN_BRANDS: list[str] = [
    'Honda', 'Hyundai', 'Kia', 'Mahindra', 'Maruti Suzuki', 'Maruti',
    'Suzuki', 'Tata', 'Toyota',
]

KNOWN_MODELS: list[str] = [
    'Sonet', 'Seltos', 'City', 'Amaze', 'WR-V', 'WRV', 'Scorpio',
    'Fortuner', 'Carens', 'Innova', 'Urban Cruiser', 'Bolero', 'Punch',
    'XUV700', 'Glanza', 'Altroz', 'XUV300', 'Tiago', 'Nexon', 'Harrier',
    'Creta', 'Verna', 'Venue', 'Brezza', 'Ertiga', 'Ciaz', 'Baleno',
    'Swift Dzire', 'Swift', 'WagonR', 'Alto', 'i10', 'i20', 'Alcazar',
]
# Sort longest first so "Swift Dzire" matches before "Swift"
KNOWN_MODELS.sort(key=len, reverse=True)

KNOWN_COLORS: list[str] = [
    'Black', 'Blue', 'Grey', 'Gray', 'Orange', 'Red', 'Silver', 'White',
]

# ---------------------------------------------------------------------------
# OCR noise correction map
# Common EasyOCR misreads on this template
# ---------------------------------------------------------------------------
OCR_CORRECTIONS: dict[str, str] = {
    # Label noise
    'brando':    'brand',
    'brandо':    'brand',   # cyrillic o
    'vehicleno': 'vehicleno',
    'chassiso':  'chassis',
    'chassisno': 'chassis',
    'ownerо':    'owner',
    'coloro':    'color',
    'modelo':    'model',
    # Value noise — model names
    'i1o':  'i10',
    'i1О':  'i10',
    'i10':  'i10',
    'i2o':  'i20',
    'i2О':  'i20',
    'wrv':  'WR-V',
    'wr-v': 'WR-V',
    'wr v': 'WR-V',
    # Vehicle number — O/0 confusion handled in regex
}

# ---------------------------------------------------------------------------
# Vehicle number regex
# Format: 2 letters + 2 digits + 2 letters + 4 digits (all 10 chars)
# Allows optional spaces/hyphens between groups
# Also handles O/0 confusion: treat digit 0 and letter O as interchangeable
# ---------------------------------------------------------------------------
_VEH_PATTERN = re.compile(
    r'\b([A-Z]{2}[A-Z0-9]{3,8}\d{3,5})\b',
    re.IGNORECASE,
)

# Chassis: 17 alphanumeric chars. OCR may insert separators such as `/` or
# `-`, which are removed during field cleaning.
_CHASSIS_PATTERN = re.compile(
    r'\b([A-Z0-9](?:[A-Z0-9/\-]{15,18})[A-Z0-9])\b',
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Label patterns — exact template labels + common OCR noise variants
# ---------------------------------------------------------------------------
_VEH_LABEL   = r'(?:Vehicle\s*No\.?|Reg(?:istration)?\s*No\.?)'
_OWN_LABEL   = r'(?:Owner(?:\s*Name)?|Name\s*of\s*Owner)'
_BRD_LABEL   = r'(?:Brand[oa]?|Make|Manufacturer)'   # Brand / Brando / Branda
_MDL_LABEL   = r'(?:Model[oa]?)'                      # Model / Modelo
_CLR_LABEL   = r'(?:Colo(?:u)?r[oa]?|Body\s*Colo(?:u)?r)'
_CHS_LABEL   = r'(?:Chassis[oa]?(?:\s*No\.?)?|VIN|Frame\s*No\.?)'

_SEP = r'[\s:\-]*'

# Stop-lookahead for joined-text patterns
_STOP_LABELS = (
    r'Vehicle\s*No|Reg\s*No|Owner|Brand|Make|Model|Colo(?:u)?r|Chassis|'
    r'Engine|Fuel|Class|Date|Registration|Certificate'
)
_STOP = rf'(?=\s*(?:{_STOP_LABELS})\b|\s*$)'

# Line patterns (no stop needed — line ends naturally)
LINE_PATTERNS: dict[str, str] = {
    'vehicle_number': rf'(?:{_VEH_LABEL}{_SEP})?([A-Z]{{2}}[A-Z0-9]{{3,8}}\d{{3,5}})\b',
    'chassis_number': rf'(?:{_CHS_LABEL}{_SEP})?([A-Z0-9](?:[A-Z0-9/\-]{{15,18}})[A-Z0-9])\b',
    'owner_name':     rf'{_OWN_LABEL}{_SEP}([A-Z][A-Za-z\s\.\'{{}}]{{2,50}})',
    'brand':          rf'{_BRD_LABEL}{_SEP}([A-Za-z][A-Za-z\s\-]{{1,30}})',
    'model':          rf'{_MDL_LABEL}{_SEP}([A-Za-z0-9][A-Za-z0-9\s\-\.\/]{{0,30}})',
    'color':          rf'{_CLR_LABEL}{_SEP}([A-Za-z][A-Za-z\s]{{0,20}})',
}

# Joined patterns (stop-lookahead required)
JOINED_PATTERNS: dict[str, str] = {
    'vehicle_number': rf'(?:{_VEH_LABEL}{_SEP})?([A-Z]{{2}}[A-Z0-9]{{3,8}}\d{{3,5}})\b',
    'chassis_number': rf'(?:{_CHS_LABEL}{_SEP})?([A-Z0-9](?:[A-Z0-9/\-]{{15,18}})[A-Z0-9])\b',
    'owner_name':     rf'{_OWN_LABEL}{_SEP}([A-Z][A-Za-z\s\.\']{{2,50}}?){_STOP}',
    'brand':          rf'{_BRD_LABEL}{_SEP}([A-Za-z][A-Za-z\s\-]{{1,30}}?){_STOP}',
    'model':          rf'{_MDL_LABEL}{_SEP}([A-Za-z0-9][A-Za-z0-9\s\-\.\/]{{0,30}}?){_STOP}',
    'color':          rf'{_CLR_LABEL}{_SEP}([A-Za-z][A-Za-z\s]{{0,20}}?){_STOP}',
}

EXPECTED_KEYS = frozenset(LINE_PATTERNS.keys())

# Words that must never appear as a field value
_NOISE = re.compile(
    r'\b(?:Vehicle|No|Reg|Registration|Certificate|Owner|Brand|Make|'
    r'Manufacturer|Model|Colour|Color|Chassis|Engine|Fuel|Class|Date|'
    r'Number|Name|Type|Of|The|And|For|With|By|No\.)\b',
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# OCR noise correction
# ---------------------------------------------------------------------------

def _correct_line(line: str) -> str:
    """Apply known OCR correction map to a single line."""
    lower = line.lower().strip()
    for noise, fix in OCR_CORRECTIONS.items():
        if lower.startswith(noise):
            line = fix.capitalize() + line[len(noise):]
            break
    return line


def _correct_value(value: str, field: str) -> str:
    """Apply value-level OCR corrections."""
    lower = value.strip().lower()
    if field == 'model':
        if lower in OCR_CORRECTIONS:
            return OCR_CORRECTIONS[lower]
        # Fix superscript digits: i¹o → i10, i²o → i20
        value = re.sub(r'[¹]', '1', value)
        value = re.sub(r'[²]', '2', value)
        value = re.sub(r'[³]', '3', value)
        value = re.sub(r'[⁰]', '0', value)
        value = re.sub(r'[oO]$', '0', value) if re.match(r'^i\d', value) else value
    return value


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _clean(value: str, field: str) -> str | None:
    value = _correct_value(value.strip(), field)
    if not value:
        return None

    if field == 'vehicle_number':
        value = re.sub(r'[^A-Za-z0-9]+', '', value).upper()
        # Must be 8-11 chars (Indian vehicle numbers are 8-10 chars)
        if not (8 <= len(value) <= 11):
            return None
        value = _correct_vehicle_number(value)
        # Require a plausible registration shape while allowing synthetic
        # dataset values such as KAZORV2558.
        if not re.match(r'^[A-Z]{2}[A-Z0-9]*\d{3,5}$', value):
            return None
        return value

    if field == 'chassis_number':
        value = _normalise_chassis_number(value)
        return value if len(value) == 17 else None

    # Text fields: strip noise words
    value = _NOISE.sub('', value)
    value = re.sub(r'\s{2,}', ' ', value).strip()
    return value if len(value) >= 2 else None


def _normalise_chassis_number(value: str) -> str:
    """Normalize VIN characters that OCR commonly confuses with digits."""
    value = re.sub(r'[^A-Za-z0-9]+', '', value).upper()
    return value.translate(str.maketrans({'O': '0', 'I': '1', 'Q': '0'}))


def _correct_vehicle_number(value: str) -> str:
    """Correct OCR substitutions only at positions constrained by plate shape."""
    if len(value) != 10:
        return value

    chars = list(value)
    for index in (2, 3, 6, 7, 8, 9):
        if chars[index] == 'O':
            chars[index] = '0'
        elif chars[index] == 'S':
            chars[index] = '9'

    for index in (4, 5):
        if chars[index] == '0':
            chars[index] = 'O'

    corrected = ''.join(chars)
    if re.fullmatch(r'[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}', corrected):
        return corrected
    return value


def _labelled_chassis_suffix(lines: list[str]) -> str | None:
    """Return a usable suffix when OCR misses part of a labelled VIN."""
    for line in lines:
        match = re.search(
            rf'{_CHS_LABEL}{_SEP}([A-Z0-9][A-Z0-9/\-]{{5,17}})',
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        candidate = re.sub(r'[^A-Za-z0-9]', '', match.group(1)).upper()
        if (
            6 <= len(candidate) < 17
            and re.search(r'[A-Z]', candidate)
            and re.search(r'\d', candidate)
        ):
            return candidate[-6:]
    return None


# ---------------------------------------------------------------------------
# Heuristic extractors (no labels needed)
# ---------------------------------------------------------------------------

def _heuristic_vehicle_number(lines: list[str]) -> str | None:
    for line in lines:
        for m in _VEH_PATTERN.finditer(line):
            candidate = re.sub(r'[\s\-]+', '', m.group(1)).upper()
            if re.match(r'^[A-Z]{2}\d{1,2}[A-Z0-9]{1,3}\d{3,5}$', candidate):
                if 8 <= len(candidate) <= 11:
                    return candidate
    return None


def _heuristic_chassis(lines: list[str]) -> str | None:
    for line in lines:
        for m in _CHASSIS_PATTERN.finditer(line):
            val = _clean(m.group(1), 'chassis_number')
            if val is None:
                continue
            # Reject if it looks like a vehicle number
            if re.match(r'^[A-Z]{2}\d', val) and len(val) <= 11:
                continue
            return val
    return None


def _heuristic_brand(lines: list[str]) -> str | None:
    for line in lines:
        for brand in KNOWN_BRANDS:
            if re.search(rf'\b{re.escape(brand)}\b', line, re.IGNORECASE):
                # Return canonical casing from dataset
                return brand
    return None


def _heuristic_model(lines: list[str]) -> str | None:
    for line in lines:
        # Skip lines that are clearly labels or vehicle numbers
        if re.search(r'Vehicle\s*No|Owner|Brand|Color|Chassis|Registration', line, re.IGNORECASE):
            continue
        for model in KNOWN_MODELS:
            if re.search(rf'\b{re.escape(model)}\b', line, re.IGNORECASE):
                return model
    return None


def _heuristic_color(lines: list[str]) -> str | None:
    for line in lines:
        for color in KNOWN_COLORS:
            if re.search(rf'\b{re.escape(color)}\b', line, re.IGNORECASE):
                return color
    return None


def _heuristic_owner(lines: list[str]) -> str | None:
    """
    Detect a person name: 2-4 capitalised words, no digits, not a label/brand/model/color.
    """
    skip = re.compile(
        r'\b(?:Registration|Certificate|Vehicle|Chassis|Engine|Fuel|'
        r'Class|Date|Model|Brand|Make|Color|Colour|Owner|Name|No)\b',
        re.IGNORECASE,
    )
    name_pat = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b')
    for line in lines:
        if skip.search(line):
            continue
        if re.search(r'\d', line):
            continue
        m = name_pat.search(line)
        if m:
            candidate = m.group(1).strip()
            if any(candidate.lower() == b.lower() for b in KNOWN_BRANDS):
                continue
            if any(candidate.lower() == c.lower() for c in KNOWN_COLORS):
                continue
            if any(candidate.lower() == mo.lower() for mo in KNOWN_MODELS):
                continue
            if len(candidate) >= 5:
                return candidate
    return None


# ---------------------------------------------------------------------------
# Voting
# ---------------------------------------------------------------------------

def _vote(candidates: list[str | None], field: str) -> str | None:
    valid = [c for c in candidates if c]
    if not valid:
        return None

    def norm(v: str) -> str:
        if field == 'chassis_number':
            return _normalise_chassis_number(v)
        if field == 'vehicle_number':
            return re.sub(r'[\s\-]+', '', v).upper()
        return v.strip().lower()

    counts: Counter[str] = Counter(norm(v) for v in valid)
    best_norm = counts.most_common(1)[0][0]
    for v in valid:
        if norm(v) == best_norm:
            return v
    return valid[0]


# ---------------------------------------------------------------------------
# Core single-pass parser
# ---------------------------------------------------------------------------

def _parse_one(raw_text: list[str]) -> dict[str, str | None]:
    fields: dict[str, str | None] = {k: None for k in EXPECTED_KEYS}

    # Apply OCR corrections to each line before parsing
    corrected = [_correct_line(line) for line in raw_text]

    # ── Pass 1: label-based line-by-line ──────────────────────────────────
    for line in corrected:
        line = line.strip()
        if not line:
            continue
        for field, pattern in LINE_PATTERNS.items():
            if fields[field] is not None:
                continue
            m = re.search(pattern, line, re.IGNORECASE)
            if m:
                cleaned = _clean(m.group(1), field)
                if cleaned:
                    fields[field] = cleaned

    # ── Pass 2: label-based joined-text fallback ──────────────────────────
    if any(v is None for v in fields.values()):
        joined = ' '.join(corrected)
        for field, pattern in JOINED_PATTERNS.items():
            if fields[field] is not None:
                continue
            m = re.search(pattern, joined, re.IGNORECASE)
            if m:
                cleaned = _clean(m.group(1), field)
                if cleaned:
                    fields[field] = cleaned

    # ── Pass 3: heuristic (label-free) ───────────────────────────────────
    if fields['vehicle_number'] is None:
        fields['vehicle_number'] = _heuristic_vehicle_number(corrected)
    if fields['chassis_number'] is None:
        fields['chassis_number'] = _heuristic_chassis(corrected)
    if fields['chassis_number'] is None:
        fields['chassis_number'] = _labelled_chassis_suffix(corrected)
    if fields['brand'] is None:
        fields['brand'] = _heuristic_brand(corrected)
    if fields['model'] is None:
        fields['model'] = _heuristic_model(corrected)
    if fields['color'] is None:
        fields['color'] = _heuristic_color(corrected)
    if fields['owner_name'] is None:
        fields['owner_name'] = _heuristic_owner(corrected)

    return fields


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse(raw_text: list[str]) -> dict[str, str | None]:
    """Single-variant parse. Used by legacy single-image path."""
    return _parse_one(raw_text)


def parse_ensemble(
    per_variant: dict[str, list[str]],
) -> dict[str, str | None]:
    """
    Parse OCR results from multiple image variants and vote on best value.
    """
    parsed_variants: list[dict[str, str | None]] = []
    for texts in per_variant.values():
        if texts:
            parsed_variants.append(_parse_one(texts))

    if not parsed_variants:
        return {k: None for k in EXPECTED_KEYS}

    result: dict[str, str | None] = {}
    for field in EXPECTED_KEYS:
        candidates = [pv.get(field) for pv in parsed_variants]
        result[field] = _vote(candidates, field)

    return result
