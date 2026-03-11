"""
test_model_setup.py
Week 1 smoke test — verifies GPU, imports, and config loading.

Usage:
    python tests/test_model_setup.py
"""

import sys


def test_imports():
    print("📦  Testing imports...")
    try:
        import torch;         print(f"   ✓ torch         {torch.__version__}")
        import transformers;  print(f"   ✓ transformers  {transformers.__version__}")
        import peft;          print(f"   ✓ peft          {peft.__version__}")
        import datasets;      print(f"   ✓ datasets      {datasets.__version__}")
        import trl;           print(f"   ✓ trl           {trl.__version__}")
        import bitsandbytes;  print(f"   ✓ bitsandbytes  {bitsandbytes.__version__}")
        import jsonschema;    print(f"   ✓ jsonschema    {jsonschema.__version__}")
        import anthropic;     print(f"   ✓ anthropic     {anthropic.__version__}")
    except ImportError as e:
        print(f"   ❌ Import failed: {e}")
        print("   Run: pip install -r requirements.txt")
        sys.exit(1)


def test_gpu():
    print("\n🖥️   Testing GPU...")
    import torch
    if not torch.cuda.is_available():
        print("   ⚠️  No GPU detected — training will use CPU (very slow)")
        print("   Consider using Google Colab Pro or Lambda Labs for training")
        return

    gpu = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"   ✓ GPU   : {gpu}")
    print(f"   ✓ VRAM  : {mem:.1f} GB")

    if mem < 14:
        print(f"   ⚠️  Less than 14GB VRAM — QLoRA may OOM on Mistral-7B")
        print(f"   Consider a smaller base model or reducing batch size")
    else:
        print(f"   ✓ Sufficient VRAM for QLoRA fine-tuning")


def test_configs():
    print("\n⚙️   Testing config loading...")
    try:
        from src.model.config import load_lora_config, load_train_config
        lora  = load_lora_config()
        train = load_train_config()
        print(f"   ✓ LoRA config  : model={lora.base_model}, r={lora.lora.r}")
        print(f"   ✓ Train config : epochs={train['num_train_epochs']}, lr={train['learning_rate']}")
    except Exception as e:
        print(f"   ❌ Config error: {e}")
        sys.exit(1)


def test_schema():
    print("\n📋  Testing schema loading...")
    import json
    from pathlib import Path
    try:
        with open(Path("configs/schema.json")) as f:
            schema = json.load(f)
        fields = list(schema["properties"]["findings"]["properties"].keys())
        print(f"   ✓ Schema loaded : {len(fields)} finding fields")
        print(f"   ✓ Fields        : {', '.join(fields)}")
    except Exception as e:
        print(f"   ❌ Schema error: {e}")
        sys.exit(1)


def test_data_pipeline():
    print("\n🗂️   Testing data module imports...")
    try:
        from src.data.downloader import verify_download
        from src.data.parser     import parse_xml_report
        from src.data.cleaner    import normalize_text, detect_normal
        print("   ✓ downloader.py imported")
        print("   ✓ parser.py imported")
        print("   ✓ cleaner.py imported")

        # Quick unit test on cleaner
        assert normalize_text("  hello   world  ") == "hello world"
        assert detect_normal("No acute cardiopulmonary process") is True
        assert detect_normal("Consolidation in right lower lobe") is False
        print("   ✓ cleaner functions work correctly")
    except Exception as e:
        print(f"   ❌ Data pipeline error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("=" * 50)
    print("  🔬  WEEK 1 SMOKE TEST")
    print("=" * 50)

    test_imports()
    test_gpu()
    test_configs()
    test_schema()
    test_data_pipeline()

    print("\n" + "=" * 50)
    print("  ✅  ALL CHECKS PASSED — Ready for Week 2!")
    print("=" * 50)
