"""
report.py
Generates a full evaluation report combining all metrics.

Usage:
    python -m src.evaluation.report
"""

import json
from pathlib import Path
from datetime import datetime
from src.evaluation.metrics import evaluate_field_extraction, print_metrics
from src.evaluation.schema_val import evaluate_schema_validity, print_schema_results

PREDICTIONS_PATH = Path("results/predictions.jsonl")
REPORT_PATH      = Path("results/eval_report.json")


def run_full_evaluation(
    predictions_path: Path = PREDICTIONS_PATH,
    output_path: Path = REPORT_PATH,
) -> dict:
    """
    Load predictions, run all evaluations, and save report.

    Args:
        predictions_path: Path to predictions.jsonl from inference.py.
        output_path:      Where to save the JSON report.
    Returns:
        Full evaluation report dict.
    """
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions not found: {predictions_path}\n"
            "Run inference.py first: python -m src.model.inference"
        )

    # Load predictions
    with open(predictions_path) as f:
        records = [json.loads(line) for line in f]

    predictions   = [r.get("prediction") for r in records]
    ground_truths = [r.get("ground_truth") for r in records]

    # Filter to successful predictions only for field metrics
    valid_pairs = [
        (p, g) for p, g in zip(predictions, ground_truths)
        if p is not None and g is not None
    ]
    valid_preds  = [p for p, _ in valid_pairs]
    valid_truths = [g for _, g in valid_pairs]

    # Run evaluations
    field_metrics  = evaluate_field_extraction(valid_preds, valid_truths)
    schema_metrics = evaluate_schema_validity(predictions)
    inference_rate = sum(1 for p in predictions if p is not None) / len(predictions)

    report = {
        "generated_at":          datetime.now().isoformat(),
        "total_samples":         len(records),
        "inference_success_rate": round(inference_rate, 4),
        "schema_validation":     schema_metrics,
        "field_extraction":      field_metrics,
    }

    # Print results
    print("\n" + "=" * 60)
    print("  FULL EVALUATION REPORT")
    print("=" * 60)
    print(f"\n  Total samples          : {report['total_samples']}")
    print(f"  Inference success rate : {inference_rate:.2%}")
    print_schema_results(schema_metrics)
    print("\n📊  Field-level Metrics:")
    print_metrics(field_metrics)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n💾  Report saved → {output_path}")

    return report


if __name__ == "__main__":
    run_full_evaluation()
