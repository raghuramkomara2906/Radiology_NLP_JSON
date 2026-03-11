"""
config.py
Loads LoRA and training configs from YAML.
Provides model + tokenizer factory with QLoRA support.

Usage:
    python -m src.model.config   (runs a quick verification)
"""

import yaml
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

CONFIG_DIR = Path("configs")


# ── Config dataclasses ────────────────────────────────────────────
@dataclass
class QuantizationConfig:
    load_in_4bit: bool            = True
    bnb_4bit_quant_type: str      = "nf4"
    bnb_4bit_compute_dtype: str   = "float16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class LoRASettings:
    r: int                  = 16
    lora_alpha: int         = 32
    lora_dropout: float     = 0.05
    bias: str               = "none"
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


@dataclass
class ProjectConfig:
    base_model:     str                = "mistralai/Mistral-7B-v0.1"
    quantization:   QuantizationConfig = field(default_factory=QuantizationConfig)
    lora:           LoRASettings       = field(default_factory=LoRASettings)


# ── YAML loaders ──────────────────────────────────────────────────
def load_lora_config(path: Path = CONFIG_DIR / "lora_config.yaml") -> ProjectConfig:
    """Load lora_config.yaml into a ProjectConfig object."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    cfg = ProjectConfig()
    cfg.base_model = raw.get("base_model", cfg.base_model)

    q = raw.get("quantization", {})
    if q:
        cfg.quantization = QuantizationConfig(**q)

    l = raw.get("lora", {})
    if l:
        cfg.lora = LoRASettings(**l)

    return cfg


def load_train_config(path: Path = CONFIG_DIR / "train_config.yaml") -> dict:
    """Load train_config.yaml as a plain dict."""
    with open(path) as f:
        return yaml.safe_load(f)


# ── BitsAndBytes config ───────────────────────────────────────────
def build_bnb_config(q: QuantizationConfig):
    """Build a BitsAndBytesConfig from QuantizationConfig."""
    from transformers import BitsAndBytesConfig

    _dtype_map = {
        "float16":  torch.float16,
        "bfloat16": torch.bfloat16,
        "float32":  torch.float32,
    }
    return BitsAndBytesConfig(
        load_in_4bit=q.load_in_4bit,
        bnb_4bit_quant_type=q.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=_dtype_map.get(q.bnb_4bit_compute_dtype, torch.float16),
        bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
    )


# ── LoRA config ───────────────────────────────────────────────────
def build_lora_config(l: LoRASettings):
    """Build a PEFT LoraConfig from LoRASettings."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=l.r,
        lora_alpha=l.lora_alpha,
        target_modules=l.target_modules,
        lora_dropout=l.lora_dropout,
        bias=l.bias,
        task_type=TaskType.CAUSAL_LM,
    )


# ── Model + tokenizer loader ──────────────────────────────────────
def load_model_and_tokenizer(cfg: ProjectConfig):
    """
    Load the base model with QLoRA quantization and its tokenizer.

    Args:
        cfg: ProjectConfig with base_model and quantization settings.
    Returns:
        Tuple of (model, tokenizer).
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"🤖  Loading model : {cfg.base_model}")
    print(f"   4-bit quant   : {cfg.quantization.load_in_4bit}")
    print(f"   Quant type    : {cfg.quantization.bnb_4bit_quant_type}")

    bnb_config = build_bnb_config(cfg.quantization)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_model, trust_remote_code=True
    )
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    print(f"✓   Model loaded on : {next(model.parameters()).device}")
    return model, tokenizer


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    lora_cfg  = load_lora_config()
    train_cfg = load_train_config()

    print("✓  LoRA config:")
    print(f"   Base model     : {lora_cfg.base_model}")
    print(f"   LoRA rank (r)  : {lora_cfg.lora.r}")
    print(f"   LoRA alpha     : {lora_cfg.lora.lora_alpha}")
    print(f"   Target modules : {lora_cfg.lora.target_modules}")
    print(f"   4-bit quant    : {lora_cfg.quantization.load_in_4bit}")

    print("\n✓  Train config:")
    print(f"   Epochs         : {train_cfg['num_train_epochs']}")
    print(f"   Batch size     : {train_cfg['per_device_train_batch_size']}")
    print(f"   Learning rate  : {train_cfg['learning_rate']}")
    print(f"   Max seq len    : {train_cfg['max_seq_length']}")

    print("\n✅  All configs loaded successfully")
