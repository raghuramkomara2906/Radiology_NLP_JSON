"""
train.py
Fine-tunes the base model using QLoRA via Hugging Face SFTTrainer.

Usage:
    python -m src.model.train
"""

from pathlib import Path
from src.model.config import (
    load_lora_config,
    load_train_config,
    load_model_and_tokenizer,
    build_lora_config,
)


def train() -> None:
    from datasets import load_from_disk
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import TrainingArguments
    from trl import SFTTrainer

    # ── Load configs ──────────────────────────────────────────────
    lora_cfg  = load_lora_config()
    train_cfg = load_train_config()

    # ── Load dataset ──────────────────────────────────────────────
    dataset_path = Path(train_cfg["dataset_path"])
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Run annotator.py first: python -m src.data.annotator"
        )
    dataset = load_from_disk(str(dataset_path))
    print(f"📦  Dataset loaded: {dataset}")

    # ── Load model + tokenizer ────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer(lora_cfg)

    # ── Prepare for QLoRA training ────────────────────────────────
    model = prepare_model_for_kbit_training(model)

    # ── Apply LoRA adapters ───────────────────────────────────────
    lora_config = build_lora_config(lora_cfg.lora)
    model       = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training arguments ────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        warmup_steps=train_cfg["warmup_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        fp16=train_cfg["fp16"],
        logging_steps=train_cfg["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        report_to=train_cfg["report_to"],
        run_name=train_cfg["run_name"],
    )

    # ── Trainer ───────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field=train_cfg["dataset_text_field"],
        max_seq_length=train_cfg["max_seq_length"],
        packing=train_cfg["packing"],
    )

    # ── Train ─────────────────────────────────────────────────────
    print("\n🚂  Starting training...")
    trainer.train()

    # ── Save adapter ──────────────────────────────────────────────
    adapter_path = Path(train_cfg["output_dir"]) / "final_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"\n✅  Training complete. Adapter saved → {adapter_path}")


if __name__ == "__main__":
    train()
