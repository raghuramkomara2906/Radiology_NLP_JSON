# 🫁 Radiology Report → Structured JSON

LLM-based NLP pipeline that transforms unstructured radiology reports into validated structured JSON using LoRA fine-tuning.

## 📋 Overview

| | |
|---|---|
| **Dataset** | OpenI Indiana University Chest X-ray (~3,955 reports) |
| **Base Model** | Mistral-7B-v0.1 |
| **Fine-tuning** | QLoRA via Hugging Face PEFT |
| **Output** | Schema-validated structured JSON |
| **Team** | 2 people — 5–6 weeks |

## 🗂️ Project Structure

```
radiology-json-nlp/
├── data/
│   ├── raw/              # Downloaded XML + PNG files
│   ├── processed/        # Cleaned CSVs and JSONL
│   └── annotated/        # LLM-labeled training pairs
├── src/
│   ├── data/             # Download, parse, clean, annotate
│   ├── model/            # Config, train, inference
│   └── evaluation/       # Metrics, schema validation, reporting
├── notebooks/            # EDA and exploration
├── configs/              # YAML configs + JSON schema
├── tests/                # Unit tests
└── results/              # Metrics, plots, outputs
```

## 🚀 Setup

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/radiology-json-nlp.git
cd radiology-json-nlp

# Virtual environment
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Environment variables
cp .env.example .env
# Edit .env and add your API keys
```

## 🏃 Running the Pipeline

```bash
# Week 1 — Data Pipeline (Person A)
python -m src.data.downloader --no-images   # Download dataset
python -m src.data.parser                   # Parse XMLs → DataFrame
python -m src.data.cleaner                  # Clean + filter

# Week 2 — Annotation (Person A)
python -m src.data.annotator                # LLM-assisted annotation

# Week 3 — Training (Person B)
python -m src.model.train                   # Fine-tune with LoRA

# Week 4 — Inference + Eval (Both)
python -m src.model.inference               # Run on test set
python -m src.evaluation.report             # Generate eval report

# Smoke test
python tests/test_model_setup.py
```

## 👥 Team

| Person | Role | Branch |
|--------|------|--------|
| Person A | Data & Pipeline | `dev/data-pipeline` |
| Person B | Model & Evaluation | `dev/model-training` |

## 📊 Target Metrics

| Metric | Target |
|--------|--------|
| Field-level F1 | > 0.90 |
| Schema pass rate | > 0.95 |
| Robustness consistency | > 0.85 |
| Inference latency | < 2s/report |

## 📝 Citation

OpenI dataset: Demner-Fushman D, et al. *Preparing a collection of radiology examinations for distribution and retrieval.* JAMIA 2015. [PubMed](https://pubmed.ncbi.nlm.nih.gov/26133894/)
