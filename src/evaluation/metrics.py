"""
metrics.py
Field-level F1, precision, and recall evaluation for structured JSON extraction.
"""

import json
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score
from typing import List, Dict


SCHEMA_PATH = Path("configs/schema.json")

with open(SCHEMA_PATH) as f:
    _SCHEMA = json.load(f)

# All evaluable fields
BOOLEAN_FIELDS = list(_SCHEMA["properties"]["findings"]["properties"].keys())
STRING_FIELDS  = ["impression", "urgency", "modality", "laterality"]
ALL_FIELDS     = BOOLEAN_FIELDS + STRING_FIELDS


def _extract_field(record: dict, field: str):
    """Extract a field value from a nested prediction/label dict."""
    if field in BOOLEAN_FIELDS:
        return record.get("findings", {}).get(field)
    return record.get(field)


def evaluate_field_extraction(
    predictions: List[dict],
    ground_truths: List[dict],
) -> Dict[str, dict]:
    """
    Compute per-field F1, precision, and recall.

    Args:
        predictions:   List of predicted JSON dicts.
        ground_truths: List of ground truth JSON dicts.
    Returns:
        Dict mapping field name → {f1, precision, recall, support}.
    """
    results = {}

    for field in ALL_FIELDS:
        preds, truths = [], []

        for pred, truth in zip(predictions, ground_truths):
            p = _extract_field(pred, field)
            t = _extract_field(truth, field)
            if p is not None and t is not None:
                preds.append(str(p))
                truths.append(str(t))

        if not preds:
            continue

        results[field] = {
            "f1":        round(f1_score(truths, preds, average="weighted", zero_division=0), 4),
            "precision": round(precision_score(truths, preds, average="weighted", zero_division=0), 4),
            "recall":    round(recall_score(truths, preds, average="weighted", zero_division=0), 4),
            "support":   len(preds),
        }

    # Macro average
    if results:
        results["macro_avg"] = {
            "f1":        round(np.mean([v["f1"]        for v in results.values()]), 4),
            "precision": round(np.mean([v["precision"] for v in results.values()]), 4),
            "recall":    round(np.mean([v["recall"]    for v in results.values()]), 4),
            "support":   sum(v["support"] for v in results.values()),
        }

    return results


def print_metrics(results: dict) -> None:
    """Pretty-print evaluation results."""
    print(f"\n{'Field':<25} {'F1':>8} {'Precision':>12} {'Recall':>10} {'Support':>10}")
    print("-" * 70)
    for field, vals in results.items():
        if field == "macro_avg":
            print("-" * 70)
        print(
            f"{field:<25} {vals['f1']:>8.4f} {vals['precision']:>12.4f} "
            f"{vals['recall']:>10.4f} {vals['support']:>10}"
        )
