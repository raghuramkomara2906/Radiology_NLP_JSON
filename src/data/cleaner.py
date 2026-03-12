"""
cleaner.py
Cleans, filters, normalizes, and enriches the parsed OpenI DataFrame.

Usage:
    python -m src.data.cleaner
"""

import re
import json
import pandas as pd
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")

# ── Normal / abnormal keyword patterns ───────────────────────────
_NORMAL_PATTERNS = [
    r"\bnormal\b",
    r"no acute",
    r"no acute cardiopulmonary",
    r"unremarkable",
    r"within normal limits",
    r"no abnormality",
    r"no significant",
    r"clear lungs",
    r"lungs are clear",
    r"no acute findings",
]

_ABNORMAL_PATTERNS = [
    r"pneumonia", r"consolidation", r"effusion",
    r"pneumothorax", r"fracture", r"opacity",
    r"atelectasis", r"cardiomegaly", r"edema",
    r"infiltrate", r"mass", r"nodule", r"lesion",
    r"pleural", r"pericardial",
]

_FINDING_KEYWORDS = {
    "mention_consolidation": r"consolidation",
    "mention_effusion":      r"effusion",
    "mention_pneumothorax":  r"pneumothorax",
    "mention_cardiomegaly":  r"cardiomegaly|cardiac enlargement",
    "mention_opacity":       r"opacity|opacit",
    "mention_atelectasis":   r"atelectasis",
    "mention_fracture":      r"fracture",
    "mention_edema":         r"edema",
    "mention_normal":        r"normal|clear|unremarkable",
    "mention_negation":      r"\bno\b|\bnot\b|\bwithout\b",
}


# ── Text normalization ────────────────────────────────────────────
def normalize_text(text: str) -> str:
    """Clean and normalize a text field."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)           # Collapse whitespace
    text = re.sub(r"XXXX", "", text)            # Remove redaction tokens
    text = re.sub(r"\b\d{6,}\b", "", text)      # Remove long numeric IDs
    text = text.replace("''", '"')              # Normalize quotes
    return text.strip()


def detect_normal(impression: str) -> bool:
    """Return True if impression indicates a normal/unremarkable study."""
    text        = impression.lower()
    has_normal   = any(re.search(p, text) for p in _NORMAL_PATTERNS)
    has_abnormal = any(re.search(p, text) for p in _ABNORMAL_PATTERNS)
    return has_normal and not has_abnormal


def detect_keywords(findings: str) -> dict:
    """Return a dict of boolean mention flags for key findings."""
    text = findings.lower()
    return {key: bool(re.search(pat, text)) for key, pat in _FINDING_KEYWORDS.items()}


# ── Main cleaning pipeline ────────────────────────────────────────
def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
    1. Normalize text fields
    2. Drop parse errors
    3. Drop missing/short findings
    4. Deduplicate
    5. Add derived feature columns

    Args:
        df: Raw DataFrame from parser.py.
    Returns:
        Cleaned DataFrame.
    """
    print("🧹  Running cleaning pipeline...")
    original_len = len(df)
    df = df.copy()

    # 1. Normalize all text fields
    for col in ["findings", "impression", "indication", "comparison"]:
        df[col] = df[col].apply(normalize_text)

    # 2. Drop rows with parse errors
    if "parse_error" in df.columns:
        df = df[df["parse_error"].isna()].copy()

    # 3. Drop rows missing both key sections
    df = df[df["findings"].ne("") | df["impression"].ne("")]

    # 4. Drop very short findings (< 5 words)
    df["findings_word_count"]   = df["findings"].str.split().str.len().fillna(0).astype(int)
    df["impression_word_count"] = df["impression"].str.split().str.len().fillna(0).astype(int)
    df = df[df["findings_word_count"] >= 5]

    # 5. Deduplicate on findings text
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["findings"]).copy()
    removed_dupes = before_dedup - len(df)
    if removed_dupes:
        print(f"   Removed {removed_dupes} duplicate reports")

    # 6. Add derived columns
    df["is_normal"]   = df["impression"].apply(detect_normal).astype(bool)
    df["has_both"]    = df["findings"].ne("") & df["impression"].ne("")
    df["full_report"] = df.apply(
        lambda r: f"FINDINGS: {r['findings']}\nIMPRESSION: {r['impression']}".strip(),
        axis=1,
    )

    # 7. Keyword mention flags
    keyword_df = df["findings"].apply(detect_keywords).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), keyword_df], axis=1)

    # 8. Final reset
    df = df.reset_index(drop=True)
    df["is_normal"] = df["is_normal"].astype(bool)
    df["has_both"]  = df["has_both"].astype(bool)

    print(f"\n📊  Cleaning Results:")
    print(f"   Original rows  : {original_len}")
    print(f"   After cleaning : {len(df)}")
    print(f"   Removed total  : {original_len - len(df)}")
    print(f"   Normal cases   : {df['is_normal'].sum()}")
    print(f"   Abnormal cases : {(~df['is_normal']).sum()}")
    print(f"   Has both sects : {df['has_both'].sum()}")

    return df


# ── Save outputs ──────────────────────────────────────────────────
def save_clean_dataset(df: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> None:
    """
    Save cleaned data as CSV and JSONL.

    Args:
        df:      Cleaned DataFrame.
        out_dir: Output directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Drop non-serializable list columns for CSV
    csv_df = df.drop(
        columns=["image_ids", "image_paths", "mesh_terms"], errors="ignore"
    )
    csv_path = out_dir / "openi_clean.csv"
    csv_df.to_csv(csv_path, index=False)

    # JSONL — one record per line, ready for annotator.py
    jsonl_path = out_dir / "openi_clean.jsonl"
    with open(jsonl_path, "w") as f:
        for _, row in df.iterrows():
            record = {
                "report_id":   row["report_id"],
                "findings":    row["findings"],
                "impression":  row["impression"],
                "indication":  row.get("indication", ""),
                "full_report": row["full_report"],
                "is_normal":   bool(row["is_normal"]),
                "has_both":    bool(row["has_both"]),
            }
            f.write(json.dumps(record) + "\n")

    print(f"\n💾  Saved:")
    print(f"   CSV   → {csv_path}  ({len(df)} rows)")
    print(f"   JSONL → {jsonl_path}  ({len(df)} records)")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    parsed_path = PROCESSED_DIR / "openi_parsed.csv"
    if not parsed_path.exists():
        raise FileNotFoundError(
            "Run parser.py first:  python -m src.data.parser"
        )

    df_raw   = pd.read_csv(parsed_path)
    df_clean = clean_dataframe(df_raw)
    save_clean_dataset(df_clean)
