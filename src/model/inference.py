"""
inference.py
Loads the fine-tuned LoRA adapter and runs inference on radiology reports.

Usage:
    python -m src.model.inference
"""

import json
import torch
import jsonschema
from pathlib import Path
from src.model.config import load_lora_config, build_bnb_config

SCHEMA_PATH  = Path("configs/schema.json")
ADAPTER_PATH = Path("checkpoints/radiology-lora-v1/final_adapter")

PROMPT_TEMPLATE = (
    "### Task:\n"
    "Extract structured JSON from the radiology report below.\n"
    "Return ONLY valid JSON. No markdown, no explanation.\n\n"
    "### Report:\n{report}\n\n"
    "### JSON Output:\n"
)

with open(SCHEMA_PATH) as f:
    SCHEMA = json.load(f)


def load_inference_model(adapter_path: Path = ADAPTER_PATH):
    """Load fine-tuned model + tokenizer for inference."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    lora_cfg   = load_lora_config()
    bnb_config = build_bnb_config(lora_cfg.quantization)

    print(f"🔍  Loading adapter from {adapter_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        lora_cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("✓  Model ready for inference")
    return model, tokenizer


def extract_json_from_report(
    report_text: str,
    model,
    tokenizer,
    max_retries: int = 3,
) -> dict:
    """
    Run inference on a single report with schema validation and retry.

    Args:
        report_text: Raw report text (FINDINGS + IMPRESSION).
        model:       Fine-tuned model.
        tokenizer:   Tokenizer.
        max_retries: Number of generation retries on parse/validation failure.
    Returns:
        Dict with status, data (or error), and attempts count.
    """
    prompt = PROMPT_TEMPLATE.format(report=report_text)
    error  = ""

    for attempt in range(1, max_retries + 1):
        retry_prompt = prompt
        if attempt > 1:
            retry_prompt += f"\n[Previous attempt failed: {error}. Try again.]\n"

        inputs = tokenizer(retry_prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        raw = generated.strip().strip("```json").strip("```").strip()

        try:
            parsed = json.loads(raw)
            jsonschema.validate(instance=parsed, schema=SCHEMA)
            return {"status": "success", "data": parsed, "attempts": attempt}

        except json.JSONDecodeError as e:
            error = f"JSON error: {e}"
        except jsonschema.ValidationError as e:
            error = f"Schema error: {e.message}"

    return {"status": "failed", "error": error, "attempts": max_retries}


def run_inference_on_testset(
    test_jsonl: Path,
    adapter_path: Path = ADAPTER_PATH,
    output_path: Path = Path("results/predictions.jsonl"),
) -> None:
    """Run inference on a full test JSONL file and save predictions."""
    model, tokenizer = load_inference_model(adapter_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(test_jsonl) as f:
        records = [json.loads(line) for line in f]

    print(f"\n🔍  Running inference on {len(records)} reports...")
    success, failed = 0, 0

    with open(output_path, "w") as out_f:
        for rec in records:
            result = extract_json_from_report(rec["full_report"], model, tokenizer)
            entry  = {
                "report_id": rec["report_id"],
                "status":    result["status"],
                "prediction": result.get("data"),
                "ground_truth": rec.get("label"),
                "attempts":  result["attempts"],
            }
            out_f.write(json.dumps(entry) + "\n")
            if result["status"] == "success":
                success += 1
            else:
                failed += 1

    print(f"\n✅  Inference complete:")
    print(f"   Success : {success} / {len(records)}")
    print(f"   Failed  : {failed} / {len(records)}")
    print(f"   Output  → {output_path}")


if __name__ == "__main__":
    test_path = Path("data/annotated/hf_dataset")
    if not test_path.exists():
        print("⚠️  No test dataset found. Run annotator.py first.")
    else:
        from datasets import load_from_disk
        ds = load_from_disk(str(test_path))
        test_records = [
            {"report_id": r["report_id"], "full_report": r["report_text"], "label": json.loads(r["label_json"])}
            for r in ds["test"]
        ]
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
            for r in test_records:
                tmp.write(json.dumps(r) + "\n")
            tmp_path = tmp.name

        run_inference_on_testset(Path(tmp_path))
        os.unlink(tmp_path)
