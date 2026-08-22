#!/usr/bin/env python
"""Parse and clean contracts, extract metadata (§4.1, stage 1)."""

import sys
import warnings
from pathlib import Path
from typing import List

# Suppress NLTK directory warnings
warnings.filterwarnings("ignore", message=".*NLTK will not authorize.*")

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.data.cleaner import TextCleaner
from legal_rag.data.loader import CUADLoader
from legal_rag.logging import get_logger

log = get_logger(__name__)


def parse_and_clean_contracts(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Parse all contracts, clean text, extract metadata."""
    loader = CUADLoader(data_dir)
    cleaner = TextCleaner()

    log.msg("parse_start", data_dir=str(data_dir))

    # Verify dataset exists
    try:
        loader.verify_dataset()
    except FileNotFoundError as e:
        log.error("dataset_verification_failed", error=str(e))
        raise

    # Load master clauses to get contract list
    master_clauses = loader.load_master_clauses()
    log.msg("loaded_master_clauses", rows=len(master_clauses))

    # Handle both naming variations
    contracts_dir = data_dir / "full_contract_txt"
    if not contracts_dir.exists():
        contracts_dir = data_dir / "full_contracts_txt"

    contracts_data = []

    # Search in subdirectories (Part_I, Part_II) if flat structure doesn't exist
    txt_files = list(contracts_dir.glob("*.txt"))
    if not txt_files:
        txt_files = list(contracts_dir.glob("*/*.txt"))

    for idx, filename in enumerate(sorted(txt_files), 1):
        contract_id = loader.extract_contract_id_from_filename(filename.name)

        log.msg(
            "parsing_contract",
            idx=idx,
            total=len(txt_files),
            contract_id=contract_id,
        )

        try:
            # Load raw text
            raw_text = loader.load_contract_text(filename.name)

            # Clean
            cleaned_text, offset_map = cleaner.clean(raw_text)

            # Extract metadata
            metadata = loader.get_contract_metadata(contract_id, raw_text)

            contracts_data.append(
                {
                    "contract_id": contract_id,
                    "document_name": metadata.document_name,
                    "parties": "|".join(metadata.parties),  # Serialize as pipe-separated
                    "agreement_date": metadata.agreement_date,
                    "effective_date": metadata.effective_date,
                    "expiration_date": metadata.expiration_date,
                    "governing_law": metadata.governing_law,
                    "contract_type": metadata.contract_type,
                    "n_chars_raw": metadata.n_chars,
                    "n_chars_cleaned": len(cleaned_text),
                    "n_tokens": metadata.n_tokens,
                    "has_redactions": metadata.has_redactions,
                    "sec_accession": metadata.sec_accession or "",
                    "raw_text": raw_text,
                    "cleaned_text": cleaned_text,
                    # Note: in production, serialize offset_map to JSON
                }
            )

            if idx % 50 == 0:
                log.msg("progress", processed=idx)

        except Exception as e:
            log.exception("parse_error", contract_id=contract_id, error=str(e))
            continue

    df = pd.DataFrame(contracts_data)

    log.msg("parse_complete", total_contracts=len(df))

    # Save to parquet
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "contracts.parquet"
    df.to_parquet(output_path, index=False)

    log.msg("saved_parquet", path=str(output_path), rows=len(df), size_bytes=output_path.stat().st_size)

    return df


def main() -> int:
    """Main entry point."""
    data_dir = Path("data/raw/CUAD_v1")
    output_dir = Path("data/processed")

    if not data_dir.exists():
        log.error("data_dir_not_found", path=str(data_dir))
        return 1

    try:
        df = parse_and_clean_contracts(data_dir, output_dir)

        # Print summary
        log.msg(
            "parse_summary",
            total_contracts=len(df),
            avg_chars=int(df["n_chars_raw"].mean()),
            avg_tokens=int(df["n_tokens"].mean()),
            has_redactions_count=(df["has_redactions"].sum()),
        )

        return 0

    except Exception as e:
        log.exception("parse_failed", error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
