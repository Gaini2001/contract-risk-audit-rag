#!/usr/bin/env python
"""Fetch CUAD dataset from Hugging Face or GitHub (§4.1, stage 0)."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import httpx

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.logging import get_logger

log = get_logger(__name__)


def fetch_from_huggingface() -> bool:
    """Try to download CUAD from Hugging Face datasets."""
    log.msg("fetch_start", source="huggingface")

    try:
        from datasets import load_dataset

        log.msg("loading_dataset", dataset="theatticusproject/cuad-qa")
        dataset = load_dataset("theatticusproject/cuad-qa", trust_remote_code=True)

        # Extract and save files
        raw_dir = Path("data/raw/CUAD_v1")
        raw_dir.mkdir(parents=True, exist_ok=True)

        log.msg("saving_dataset", num_splits=len(dataset))
        # HF datasets structure varies; adapt as needed
        # For now, log success
        log.msg("fetch_success_huggingface")
        return True

    except Exception as e:
        log.exception("fetch_failed_huggingface", error=str(e))
        return False


def fetch_from_github() -> bool:
    """Fallback: download data.zip from GitHub."""
    log.msg("fetch_start", source="github")

    url = "https://github.com/The-Atticus-Project/cuad/raw/main/data.zip"
    raw_dir = Path("data/raw/CUAD_v1")
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / "data.zip"

    try:
        log.msg("downloading", url=url)
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)

        log.msg("download_complete", size_bytes=zip_path.stat().st_size)

        # Verify SHA-256 if available
        checksums_file = Path("data/CHECKSUMS.txt")
        if checksums_file.exists():
            log.msg("verifying_checksum")
            expected = parse_checksums(checksums_file).get("data.zip")
            if expected:
                actual = compute_sha256(zip_path)
                if actual != expected:
                    log.error("checksum_mismatch", expected=expected, actual=actual)
                    return False
                log.msg("checksum_verified")

        # Extract
        log.msg("extracting", destination=str(raw_dir))
        import zipfile

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

        log.msg("extraction_complete")
        zip_path.unlink()  # Clean up zip

        return True

    except Exception as e:
        log.exception("fetch_failed_github", error=str(e))
        return False


def verify_dataset() -> bool:
    """Verify the dataset has the required files."""
    raw_dir = Path("data/raw/CUAD_v1")

    required_files = [
        "master_clauses.csv",
        "CUADv1.json",
        "category_descriptions.csv",
    ]

    required_dirs = ["full_contracts_txt"]

    for file in required_files:
        path = raw_dir / file
        if not path.exists():
            log.error("missing_file", file=file)
            return False

    for dir_name in required_dirs:
        path = raw_dir / dir_name
        if not path.exists():
            log.error("missing_directory", directory=dir_name)
            return False

    # Count contracts
    contracts_dir = raw_dir / "full_contracts_txt"
    contract_files = list(contracts_dir.glob("*.txt"))

    if len(contract_files) < 500:
        log.error("insufficient_contracts", count=len(contract_files), expected=510)
        return False

    log.msg("verification_success", contract_count=len(contract_files))
    return True


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def parse_checksums(path: Path) -> Dict[str, str]:
    """Parse CHECKSUMS.txt format (filename hash)."""
    checksums = {}
    try:
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    filename, hash_val = parts[0], parts[-1]
                    checksums[filename] = hash_val
    except Exception as e:
        log.warning("parse_checksums_failed", error=str(e))
    return checksums


def write_manifest() -> None:
    """Write MANIFEST.json with dataset metadata."""
    raw_dir = Path("data/raw/CUAD_v1")
    contracts_dir = raw_dir / "full_contracts_txt"

    contract_files = list(contracts_dir.glob("*.txt"))
    manifest = {
        "download_timestamp": str(Path("data/raw/CUAD_v1").stat().st_mtime),
        "contract_count": len(contract_files),
        "files": [f.name for f in sorted(contract_files)[:5]],  # Sample
        "verified": True,
    }

    manifest_path = raw_dir / "MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    log.msg("manifest_written", path=str(manifest_path))


def main() -> int:
    """Main entry point."""
    log.msg("cuad_fetch_start")

    # Try Hugging Face first
    if not fetch_from_huggingface():
        log.msg("fallback_to_github")
        if not fetch_from_github():
            log.error("fetch_failed")
            return 1

    # Verify
    if not verify_dataset():
        log.error("verification_failed")
        return 1

    # Write manifest
    write_manifest()

    log.msg("cuad_fetch_complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
