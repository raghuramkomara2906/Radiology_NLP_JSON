"""
schema_val.py
JSON schema validation and pass-rate computation.
"""

import json
import jsonschema
from pathlib import Path
from typing import List, Dict
from collections import Counter

SCHEMA_PATH = Path("configs/schema.json")

with open(SCHEMA_PATH) as f:
    SCHEMA = json.load(f)


def validate_single(prediction: dict) -> dict:
    """
    Validate one prediction against the schema.
    Returns dict with valid (bool) and error (str or None).
    """
    try:
        jsonschema.validate(instance=prediction, schema=SCHEMA)
        return {"valid": True, "error": None}
    except jsonschema.ValidationError as e:
        return {"valid": False, "error": e.message}
    except Exception as e:
        return {"valid": False, "error": str(e)}


def evaluate_schema_validity(predictions: List[dict]) -> Dict:
    """
    Compute schema pass rate over a list of predictions.

    Args:
        predictions: List of predicted JSON dicts (may include None for failures).
    Returns:
        Dict with total, valid count, pass_rate, and common errors.
    """
    total    = len(predictions)
    valid    = 0
    errors   = []

    for pred in predictions:
        if pred is None:
            errors.append("None prediction (inference failed)")
            continue
        result = validate_single(pred)
        if result["valid"]:
            valid += 1
        else:
            errors.append(result["error"])

    # Most common error types
    error_counts = Counter(errors).most_common(5)

    return {
        "total":        total,
        "valid":        valid,
        "invalid":      total - valid,
        "pass_rate":    round(valid / total, 4) if total else 0.0,
        "common_errors": [{"error": e, "count": c} for e, c in error_counts],
    }


def print_schema_results(results: dict) -> None:
    """Pretty-print schema validation results."""
    print(f"\n📋  Schema Validation Results:")
    print(f"   Total predictions : {results['total']}")
    print(f"   Valid             : {results['valid']}")
    print(f"   Invalid           : {results['invalid']}")
    print(f"   Pass rate         : {results['pass_rate']:.2%}")
    if results["common_errors"]:
        print(f"\n   Top errors:")
        for item in results["common_errors"]:
            print(f"   [{item['count']:>3}x]  {item['error'][:80]}")
