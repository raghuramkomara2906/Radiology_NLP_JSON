"""
parser.py
Parses OpenI XML radiology reports into a structured pandas DataFrame.

Usage:
    python -m src.data.parser
"""

import xml.etree.ElementTree as ET
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────
XML_DIR = Path("data/raw/ecgen-radiology")
IMG_DIR = Path("data/raw/images")
OUT_DIR = Path("data/processed")


# ── Single report parser ──────────────────────────────────────────
def parse_xml_report(xml_path: Path) -> dict:
    """
    Parse one OpenI XML file into a flat dictionary.

    Args:
        xml_path: Path to the .xml report file.
    Returns:
        Dict with parsed fields, or error dict on failure.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Report ID from <uId>
        uid_el    = root.find(".//uId")
        report_id = uid_el.get("id") if uid_el is not None else xml_path.stem

        # All AbstractText sections (FINDINGS, IMPRESSION, etc.)
        sections = {}
        for el in root.findall(".//AbstractText"):
            label          = (el.get("Label") or "UNKNOWN").upper()
            sections[label] = (el.text or "").strip()

        # Linked image IDs  e.g. CXR1_1, CXR1_2
        image_ids = [
            img.get("id")
            for img in root.findall(".//parentImage")
            if img.get("id")
        ]

        # MeSH terms (clinical vocabulary tags)
        mesh_terms = [
            el.text.strip()
            for el in root.findall(".//MeshHeading/DescriptorName")
            if el.text
        ]

        return {
            "report_id":   report_id,
            "comparison":  sections.get("COMPARISON", ""),
            "indication":  sections.get("INDICATION", ""),
            "findings":    sections.get("FINDINGS", ""),
            "impression":  sections.get("IMPRESSION", ""),
            "image_ids":   image_ids,
            "image_count": len(image_ids),
            "mesh_terms":  mesh_terms,
            "source_file": xml_path.name,
        }

    except ET.ParseError as e:
        return {"report_id": xml_path.stem, "parse_error": str(e)}
    except Exception as e:
        return {"report_id": xml_path.stem, "parse_error": str(e)}


# ── Batch loader ──────────────────────────────────────────────────
def load_all_reports(xml_dir: Path = XML_DIR) -> pd.DataFrame:
    """
    Load and parse all XML files in a directory.

    Args:
        xml_dir: Directory containing .xml report files.
    Returns:
        DataFrame with one row per report.
    """
    xml_files = sorted(xml_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in {xml_dir}")

    print(f"📂  Found {len(xml_files)} XML files in {xml_dir}")

    records, errors = [], []
    for xml_file in tqdm(xml_files, desc="Parsing XMLs"):
        record = parse_xml_report(xml_file)
        if "parse_error" in record:
            errors.append(record)
        else:
            records.append(record)

    if errors:
        print(f"⚠️   Skipped {len(errors)} files due to parse errors")

    df = pd.DataFrame(records)
    print(f"✓   Parsed {len(df)} reports successfully")
    return df


# ── Image path resolver ───────────────────────────────────────────
def resolve_image_paths(df: pd.DataFrame, img_dir: Path = IMG_DIR) -> pd.DataFrame:
    """
    Add resolved local image paths to the DataFrame.

    Args:
        df:      DataFrame from load_all_reports().
        img_dir: Directory containing PNG images.
    Returns:
        DataFrame with image_paths and images_found columns added.
    """
    def get_paths(image_ids):
        return [
            str(img_dir / f"{img_id}.png")
            for img_id in image_ids
            if (img_dir / f"{img_id}.png").exists()
        ]

    df = df.copy()
    df["image_paths"]  = df["image_ids"].apply(get_paths)
    df["images_found"] = df["image_paths"].apply(len)
    return df


# ── Stats printer ─────────────────────────────────────────────────
def print_parse_stats(df: pd.DataFrame) -> None:
    has_findings   = df["findings"].str.strip().ne("").sum()
    has_impression = df["impression"].str.strip().ne("").sum()
    has_both       = (df["findings"].str.strip().ne("") & df["impression"].str.strip().ne("")).sum()

    print("\n📊  Parse Statistics:")
    print(f"   Total reports       : {len(df)}")
    print(f"   Has FINDINGS        : {has_findings}")
    print(f"   Has IMPRESSION      : {has_impression}")
    print(f"   Has BOTH sections   : {has_both}")
    print(f"   Has COMPARISON      : {df['comparison'].str.strip().ne('').sum()}")
    print(f"   Has INDICATION      : {df['indication'].str.strip().ne('').sum()}")
    print(f"   Has linked images   : {(df['image_count'] > 0).sum()}")
    print(f"   Multi-image reports : {(df['image_count'] > 1).sum()}")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_all_reports()
    df = resolve_image_paths(df)
    print_parse_stats(df)

    out = OUT_DIR / "openi_parsed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n💾  Saved → {out}")
