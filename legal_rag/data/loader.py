"""CUAD dataset loading and parsing (§2)."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class ContractMetadata:
    """Contract-level metadata extracted from master_clauses.csv."""

    contract_id: str
    document_name: str
    parties: List[str]
    agreement_date: Optional[str]
    effective_date: Optional[str]
    expiration_date: Optional[str]
    governing_law: str
    contract_type: str
    n_chars: int
    n_tokens: int
    has_redactions: bool
    sec_accession: Optional[str]


class CUADLoader:
    """Load and parse CUAD dataset."""

    def __init__(self, data_dir: Path) -> None:
        """Initialize with path to CUAD dataset."""
        self.data_dir = Path(data_dir)
        self.master_clauses_path = self.data_dir / "master_clauses.csv"

        # Handle naming variations
        if (self.data_dir / "CUAD_v1.json").exists():
            self.cuad_json_path = self.data_dir / "CUAD_v1.json"
        else:
            self.cuad_json_path = self.data_dir / "CUADv1.json"

        if (self.data_dir / "full_contract_txt").exists():
            self.contracts_dir = self.data_dir / "full_contract_txt"
        else:
            self.contracts_dir = self.data_dir / "full_contracts_txt"

        self.category_descriptions_path = self.data_dir / "category_descriptions.csv"

    def verify_dataset(self) -> bool:
        """Verify that all required files exist."""
        required = [
            self.master_clauses_path,
            self.cuad_json_path,
            self.contracts_dir,
        ]
        for path in required:
            if not path.exists():
                raise FileNotFoundError(f"Missing: {path}")
        return True

    def load_master_clauses(self) -> pd.DataFrame:
        """Load master_clauses.csv (511 rows × 83 columns)."""
        return pd.read_csv(self.master_clauses_path)

    def load_cuad_json(self) -> Dict[str, Any]:
        """Load CUADv1.json (SQuAD 2.0-style format)."""
        with open(self.cuad_json_path, "r") as f:
            return json.load(f)

    def load_category_descriptions(self) -> pd.DataFrame:
        """Load category_descriptions.csv for category routing."""
        return pd.read_csv(self.category_descriptions_path)

    def extract_categories_from_master_clauses(self) -> List[str]:
        """Extract the 41 category names from the taxonomy (already validated)."""
        from legal_rag.data.taxonomy import ALL_CATEGORIES
        return ALL_CATEGORIES

    def load_contract_text(self, filename: str) -> str:
        """Load raw contract text from txt file (handle nested directories)."""
        # Try direct path first
        path = self.contracts_dir / filename
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return f.read()

        # Try searching in subdirectories (Part_I, Part_II, etc.)
        for subdir in self.contracts_dir.iterdir():
            if subdir.is_dir():
                path = subdir / filename
                if path.exists():
                    with open(path, "r", encoding="utf-8") as f:
                        return f.read()

        raise FileNotFoundError(f"Contract not found: {filename} in {self.contracts_dir}")

    def extract_contract_id_from_filename(self, filename: str) -> str:
        """Extract contract_id slug from filename (remove .txt, .pdf, .PDF, etc.)."""
        return re.sub(r"\.(txt|pdf|PDF|docx|DOCX)$", "", filename, flags=re.IGNORECASE).strip()

    def extract_sec_accession(self, filename: str) -> Optional[str]:
        """Extract SEC accession number if present in filename."""
        # SEC files often have format like: "0001193125-20-000123_exhibit10d.txt"
        match = re.search(r"(\d{10}-\d{2}-\d{6})", filename)
        return match.group(1) if match else None

    def parse_date(self, date_str: Optional[str]) -> Optional[str]:
        """Parse and normalize date to ISO format."""
        if not date_str or pd.isna(date_str):
            return None

        date_str = str(date_str).strip()
        if date_str.lower() in ["", "none", "n/a", "na"]:
            return None

        # Try common formats — this is a simplified version
        # In production, use dateparser or similar
        try:
            # Assume already in a standard format or handle common cases
            return date_str[:10]  # Take first 10 chars (YYYY-MM-DD)
        except Exception:
            return None

    def parse_parties(self, parties_str: Optional[str]) -> List[str]:
        """Parse parties field into a list."""
        if not parties_str or pd.isna(parties_str):
            return []

        parties_str = str(parties_str).strip()
        # Simple split on " and " or " & " or ";"
        parties = re.split(r"\s+and\s+|\s*&\s*|\s*;\s*", parties_str)
        return [p.strip() for p in parties if p.strip()]

    def get_contract_metadata(self, contract_id: str, raw_text: str) -> ContractMetadata:
        """Extract metadata for a contract from master_clauses and the text."""
        df = self.load_master_clauses()

        # Find row for this contract
        # The first column is either filename or document name
        row = None
        for _, r in df.iterrows():
            if contract_id in str(r.iloc[0]):
                row = r
                break

        if row is None:
            raise ValueError(f"Contract not found in master_clauses: {contract_id}")

        # Extract fields (exact column names depend on the CSV structure)
        # For now, assume they exist; real code would be more defensive
        return ContractMetadata(
            contract_id=contract_id,
            document_name=self._safe_get(row, "Document Name", ""),
            parties=self.parse_parties(self._safe_get(row, "Parties", "")),
            agreement_date=self.parse_date(self._safe_get(row, "Agreement Date", "")),
            effective_date=self.parse_date(self._safe_get(row, "Effective Date", "")),
            expiration_date=self.parse_date(self._safe_get(row, "Expiration Date", "")),
            governing_law=self._safe_get(row, "Governing Law", ""),
            contract_type=self._infer_contract_type(contract_id),
            n_chars=len(raw_text),
            n_tokens=self._estimate_tokens(raw_text),
            has_redactions="[***]" in raw_text,
            sec_accession=self.extract_sec_accession(contract_id),
        )

    @staticmethod
    def _safe_get(row: Any, key: str, default: str = "") -> str:
        """Safely get a value from a DataFrame row."""
        try:
            val = row[key]
            return "" if pd.isna(val) else str(val).strip()
        except KeyError:
            return default

    def _infer_contract_type(self, contract_id: str) -> str:
        """Infer contract type from filename or document name."""
        # Heuristic: extract common patterns from contract_id
        # In production, use master_clauses or document_name
        type_patterns = {
            "dist": "Distributor Agreement",
            "license": "License Agreement",
            "nda": "Non-Disclosure Agreement",
            "supply": "Supply Agreement",
            "joint": "Joint Venture",
            "endorse": "Endorsement Agreement",
        }

        for pattern, contract_type in type_patterns.items():
            if pattern in contract_id.lower():
                return contract_type

        return "Other"

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token estimate (word count / 0.75)."""
        words = len(text.split())
        return max(1, int(words / 0.75))
