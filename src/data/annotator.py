"""
annotator.py
LLM-assisted annotation pipeline.
Generates structured JSON labels from radiology report text using Claude.

Usage:
    python -m src.data.annotator
    python -m src.data.annotator --limit 100  # annotate first 100 only
"""

import os
import json
import time
import argparse
import jsonschema
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
ANNOTATED_DIR = Path("data/annotated")
SCHEMA_PATH   = Path("configs/schema.json")

# ── Load schema ───────────────────────────────────────────────────
with open(SCHEMA_PATH) as f:
    SCHEMA = json.load(f)

# ── Prompt template ───────────────────────────────────────────────
SYSTEM_PROMPT = """You are a clinical NLP expert specializing in radiology report understanding.
Extract structured information from chest X-ray radiology reports.
Return ONLY valid JSON that matches the schema exactly.
No explanation, no markdown, no code blocks — just raw JSON.

Rules:
- boolean fields: true if finding is present/detected, false if absent or not mentioned
- urgency: "critical" for emergency findings, "urgent" for needs-attention findings, "routine" otherwise
- normal: true ONLY if the report explicitly states no abnormalities
- modality: almost always "CXR" for chest X-ray reports
- laterality: "left", "right", "bilateral", or null if not mentioned
- impression: one concise sentence summarizing the clinical conclusion"""

SCHEMA_STR = json.dumps(SCHEMA, indent=2)


def build_prompt(report_text: str) -> str:
    return f"""Schema:
{SCHEMA_STR}

Radiology Report:
{report_text}

JSON:"""


# ── Annotate single report ────────────────────────────────────────
def annotate_report(report_text: str, client, max_retries: int = 3) -> dict:
    """
    Send a report to Claude and get back structured JSON.

    Args:
        report_text: Full report text (FINDINGS + IMPRESSION).
        client:      Anthropic client instance.
        max_retries: Number of retry attempts on failure.
    Returns:
        Dict with status, data (or error), and attempts count.
    """
    prompt = build_prompt(report_text)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )

            raw = response.content[0].text.strip()

            # Strip accidental markdown fences
            raw = raw.strip("```json").strip("```").strip()

            parsed = json.loads(raw)
            jsonschema.validate(instance=parsed, schema=SCHEMA)

            return {"status": "success", "data": parsed, "attempts": attempt}

        except json.JSONDecodeError as e:
            error = f"JSON parse error: {e}"
        except jsonschema.ValidationError as e:
            error = f"Schema validation error: {e.message}"
        except Exception as e:
            error = f"API error: {e}"

        if attempt == max_retries:
            return {"status": "failed", "error": error, "attempts": attempt}

        time.sleep(1)  # Brief pause before retry

    return {"status": "failed", "error": "Max retries exceeded", "attempts": max_retries}


# ── Batch annotation ──────────────────────────────────────────────
def run_annotation(
    input_path: Path = PROCESSED_DIR / "openi_clean.jsonl",
    output_dir: Path = ANNOTATED_DIR,
    limit: int = None,
    skip_existing: bool = True,
) -> None:
    """
    Annotate all reports in a JSONL file.

    Args:
        input_path:     Path to openi_clean.jsonl.
        output_dir:     Where to save annotated JSONL.
        limit:          Only annotate this many records (for testing).
        skip_existing:  Skip reports already annotated.
    """
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input not found: {input_path}\n"
            "Run cleaner.py first: python -m src.data.cleaner"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path     = output_dir / "annotated.jsonl"
    failed_path  = output_dir / "failed.jsonl"

    # Load already-annotated report IDs to skip
    annotated_ids = set()
    if skip_existing and out_path.exists():
        with open(out_path) as f:
            for line in f:
                rec = json.loads(line)
                annotated_ids.add(rec.get("report_id"))
        print(f"⏭   Skipping {len(annotated_ids)} already-annotated reports")

    # Load records
    with open(input_path) as f:
        records = [json.loads(line) for line in f]

    if limit:
        records = records[:limit]
        print(f"⚡  Limiting to {limit} records")

    records = [r for r in records if r["report_id"] not in annotated_ids]
    print(f"\n🏷️   Annotating {len(records)} reports...")

    success_count, fail_count = 0, 0

    with open(out_path, "a") as out_f, open(failed_path, "a") as fail_f:
        for record in tqdm(records, desc="Annotating"):
            result = annotate_report(record["full_report"], client)

            if result["status"] == "success":
                annotated_record = {
                    "report_id":    record["report_id"],
                    "full_report":  record["full_report"],
                    "label":        result["data"],
                    "is_normal":    record["is_normal"],
                    "attempts":     result["attempts"],
                }
                out_f.write(json.dumps(annotated_record) + "\n")
                success_count += 1
            else:
                fail_record = {
                    "report_id": record["report_id"],
                    "error":     result.get("error"),
                    "attempts":  result["attempts"],
                }
                fail_f.write(json.dumps(fail_record) + "\n")
                fail_count += 1

            # Rate limit: ~1 request/second to be safe
            time.sleep(0.5)

    print(f"\n✅  Annotation complete:")
    print(f"   Success : {success_count}")
    print(f"   Failed  : {fail_count}")
    print(f"   Output  → {out_path}")
    if fail_count:
        print(f"   Failures→ {failed_path}")


# ── Build HuggingFace dataset ─────────────────────────────────────
def build_hf_dataset(
    annotated_path: Path = ANNOTATED_DIR / "annotated.jsonl",
    output_dir: Path = ANNOTATED_DIR / "hf_dataset",
) -> None:
    """
    Convert annotated JSONL into a Hugging Face DatasetDict (80/10/10 split).

    Args:
        annotated_path: Path to annotated.jsonl.
        output_dir:     Where to save the HF dataset.
    """
    from datasets import Dataset, DatasetDict

    PROMPT_TEMPLATE = (
        "### Task:\n"
        "Extract structured JSON from the radiology report below.\n"
        "Return ONLY valid JSON. No markdown, no explanation.\n\n"
        "### Report:\n{report}\n\n"
        "### JSON Output:\n"
    )

    with open(annotated_path) as f:
        records = [json.loads(line) for line in f]

    samples = []
    for rec in records:
        full_report = rec["full_report"] or ""
        if not isinstance(full_report, str):
            full_report = ""
        prompt = PROMPT_TEMPLATE.format(report=full_report)
        label  = json.dumps(rec["label"])
        samples.append({
            "report_id":     str(rec["report_id"]),
            "report_text":   full_report,
            "label_json":    label,
            "prompt":        prompt,
            "training_text": prompt + label,
        })

    n       = len(samples)
    train_n = int(0.8 * n)
    val_n   = int(0.9 * n)

    dataset = DatasetDict({
        "train":      Dataset.from_list(samples[:train_n]),
        "validation": Dataset.from_list(samples[train_n:val_n]),
        "test":       Dataset.from_list(samples[val_n:]),
    })

    dataset.save_to_disk(str(output_dir))
    print(f"\n📦  HuggingFace DatasetDict saved → {output_dir}")
    print(f"   Train : {len(dataset['train'])}")
    print(f"   Val   : {len(dataset['validation'])}")
    print(f"   Test  : {len(dataset['test'])}")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM annotation pipeline")
    parser.add_argument("--limit",      type=int,  default=None,  help="Limit number of reports to annotate")
    parser.add_argument("--build-only", action="store_true",      help="Skip annotation, just build HF dataset")
    args = parser.parse_args()

    if not args.build_only:
        run_annotation(limit=args.limit)

    annotated_path = ANNOTATED_DIR / "annotated.jsonl"
    if annotated_path.exists():
        build_hf_dataset()
    else:
        print("⚠️  No annotated.jsonl found — run annotation first")
