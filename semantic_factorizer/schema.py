"""Output schema validation for factorization JSONs."""

import json
import re
from typing import List, Optional, Tuple

REQUIRED_KEYS = [
    "paper_type",
    "task",
    "method",
    "datasets_benchmarks",
    "key_terms",
    "expected_baselines",
    "contribution_summary",
]

PAPER_TYPES = {
    "method", "benchmark_dataset", "survey",
    "theory", "application", "position",
}

_LIST_KEYS = ["datasets_benchmarks", "key_terms", "expected_baselines"]
_PROSE_NULLABLE = ["task", "method"]


def extract_json(raw: str) -> Optional[dict]:
    """Pull the first JSON object out of a model response.

    Tolerates markdown fences and stray prose around the object. Returns None
    if nothing parseable is found."""
    if not raw:
        return None
    text = raw.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Direct parse first
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass
    # Fall back to the outermost { ... } slice
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def validate_factors(obj: dict) -> List[str]:
    """Return a list of validation error strings (empty list = valid)."""
    errors: List[str] = []

    for key in REQUIRED_KEYS:
        if key not in obj:
            errors.append(f"missing key: {key}")
    if errors:
        return errors

    extra = [k for k in obj if k not in REQUIRED_KEYS]
    if extra:
        errors.append(f"unexpected keys: {extra}")

    if obj["paper_type"] not in PAPER_TYPES:
        errors.append(f"invalid paper_type: {obj['paper_type']!r}")

    for key in _PROSE_NULLABLE:
        v = obj[key]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            errors.append(f"{key} must be a non-empty string or null")

    for key in _LIST_KEYS:
        v = obj[key]
        if not isinstance(v, list) or any(
            not isinstance(x, str) or not x.strip() for x in v
        ):
            errors.append(f"{key} must be a list of non-empty strings")

    if len(obj.get("key_terms") or []) < 3:
        errors.append("key_terms must have at least 3 entries")

    cs = obj["contribution_summary"]
    if not isinstance(cs, str) or not cs.strip():
        errors.append("contribution_summary must be a non-empty string")

    return errors


def parse_and_validate(raw: str) -> Tuple[Optional[dict], List[str]]:
    """Parse a model response and validate it. Returns (factors, errors)."""
    obj = extract_json(raw)
    if obj is None:
        return None, ["no parseable JSON object in response"]
    errors = validate_factors(obj)
    return (obj, errors) if not errors else (None, errors)
