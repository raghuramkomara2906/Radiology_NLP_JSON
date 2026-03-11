"""
downloader.py
Downloads the OpenI Indiana University Chest X-ray dataset.

Usage:
    python -m src.data.downloader              # Download reports + images
    python -m src.data.downloader --no-images  # Reports only (faster)
"""

import os
import tarfile
import argparse
import urllib.request
from pathlib import Path
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────
RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# ── Dataset URLs ──────────────────────────────────────────────────
URLS = {
    "reports": "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz",
    "images":  "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz",
}


# ── Download helper ───────────────────────────────────────────────
class _DownloadProgress(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path) -> None:
    """Download a file with a progress bar. Skips if already exists."""
    if dest.exists():
        print(f"  ✓ Already exists: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  ↓ Downloading {dest.name} ...")
    with _DownloadProgress(unit="B", unit_scale=True, miniters=1, desc=dest.name) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    print(f"  ✓ Saved → {dest}")


def extract_archive(archive_path: Path, extract_to: Path) -> None:
    """Extract a .tgz archive."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    print(f"  📦 Extracting {archive_path.name} → {extract_to}/")
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=extract_to)
    print(f"  ✓ Extraction complete")


def verify_download(raw_dir: Path = RAW_DIR) -> dict:
    """Check downloaded file counts."""
    xml_dir = raw_dir / "ecgen-radiology"
    img_dir = raw_dir / "images"
    xml_count = len(list(xml_dir.glob("*.xml"))) if xml_dir.exists() else 0
    img_count = len(list(img_dir.glob("*.png"))) if img_dir.exists() else 0
    return {
        "xml_dir":   str(xml_dir),
        "img_dir":   str(img_dir),
        "xml_count": xml_count,
        "img_count": img_count,
        "status":    "ok" if xml_count > 3000 else "incomplete",
    }


def download_dataset(include_images: bool = True) -> dict:
    """
    Main download function.
    Args:
        include_images: If False, skips the ~1.2GB image archive.
    Returns:
        dict with download stats.
    """
    print("\n🫁  OpenI Dataset Downloader")
    print("=" * 45)

    # Reports
    reports_archive = RAW_DIR / "NLMCXR_reports.tgz"
    download_file(URLS["reports"], reports_archive)
    extract_archive(reports_archive, RAW_DIR)

    # Images (optional)
    if include_images:
        images_archive = RAW_DIR / "NLMCXR_png.tgz"
        download_file(URLS["images"], images_archive)
        extract_archive(images_archive, RAW_DIR)
    else:
        print("  ⏭  Skipping image download (--no-images flag set)")

    # Verify
    stats = verify_download(RAW_DIR)
    print("\n📊  Download Summary:")
    print(f"   XML reports : {stats['xml_count']}")
    print(f"   PNG images  : {stats['img_count']}")
    print(f"   Status      : {stats['status'].upper()}")
    return stats


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OpenI dataset")
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip image download (reports only, much faster)",
    )
    args = parser.parse_args()
    download_dataset(include_images=not args.no_images)
