#!/usr/bin/env python
"""Build evaluation gold set (§4.4, stage 4)."""

import ast
import sys
import warnings
from pathlib import Path

# Suppress NLTK directory warnings
warnings.filterwarnings("ignore", message=".*NLTK will not authorize.*")

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.data.gold import SpanAligner
from legal_rag.data.loader import CUADLoader
from legal_rag.logging import get_logger

log = get_logger(__name__)


def build_gold_set(
    data_dir: Path, contracts_path: Path, chunks_path: Path, output_dir: Path
) -> int:
    """Build gold set from master_clauses and chunks."""
    log.msg("build_gold_start")

    # Load data
    loader = CUADLoader(data_dir)
    master_clauses = loader.load_master_clauses()
    df_chunks = pd.read_parquet(chunks_path)
    df_contracts = pd.read_parquet(contracts_path)

    log.msg("loaded_data", master_clauses_rows=len(master_clauses), chunks=len(df_chunks))

    aligner = SpanAligner()
    gold_data = []
    category_resolution = {}

    # Extract categories from master_clauses
    categories = loader.extract_categories_from_master_clauses()
    log.msg("extracted_categories", count=len(categories))

    valid_contract_ids = set(df_contracts["contract_id"])
    master_clauses["extracted_id"] = master_clauses.iloc[:, 0].apply(lambda x: loader.extract_contract_id_from_filename(str(x)))
    filtered_master = master_clauses[master_clauses["extracted_id"].isin(valid_contract_ids)]
    log.msg("filtered_master_clauses", valid_contracts=len(filtered_master), total_rows=len(master_clauses))

    # Iterate over valid contracts
    for idx, (_, row) in enumerate(filtered_master.iterrows()):
        contract_id = row["extracted_id"]

        if idx % 10 == 0:
            log.msg("progress", processed=idx, total=len(filtered_master))

        # Get the raw text for this contract
        try:
            contract_row = df_contracts[df_contracts["contract_id"] == contract_id].iloc[0]
            raw_text = contract_row["raw_text"]
        except (IndexError, KeyError):
            continue

        # Get chunks for this contract
        contract_chunks = df_chunks[df_chunks["contract_id"] == contract_id].to_dict("records")

        # Iterate over categories
        for category in categories:
            extracted_col = category if category in row.index else f"{category} - Extracted"
            answer_col = f"{category}-Answer"
            if answer_col not in row.index:
                answer_col = f"{category}- Answer"
            if answer_col not in row.index:
                answer_col = f"{category} - Answer"

            if extracted_col not in row.index:
                continue

            extracted_val = row[extracted_col]
            normalized_answer = str(row.get(answer_col, "")) if answer_col in row.index and pd.notna(row.get(answer_col)) else ""

            # Skip if empty or []
            if pd.isna(extracted_val) or not str(extracted_val).strip() or str(extracted_val).strip() == "[]":
                continue

            raw_str = str(extracted_val).strip()
            try:
                spans_list = ast.literal_eval(raw_str)
                if not isinstance(spans_list, list):
                    spans_list = [raw_str]
            except Exception:
                spans_list = [raw_str]

            for span_item in spans_list:
                extracted_span = str(span_item).strip()
                if not extracted_span:
                    continue

                if category not in category_resolution:
                    category_resolution[category] = {"success": 0, "total": 0}
                category_resolution[category]["total"] += 1

                # Align to chunks
                gold_span = aligner.align_gold_spans(
                    extracted_span, normalized_answer, contract_id, category, raw_text, contract_chunks
                )

                if gold_span:
                    category_resolution[category]["success"] += 1
                    gold_data.append(
                        {
                            "query_id": gold_span.query_id,
                            "contract_id": gold_span.contract_id,
                            "category": gold_span.category,
                            "gold_spans_start": gold_span.gold_spans[0]["start"],
                            "gold_spans_end": gold_span.gold_spans[0]["end"],
                            "gold_chunk_ids": "|".join(gold_span.gold_chunk_ids),
                            "gold_parent_ids": "|".join(gold_span.gold_parent_ids),
                            "normalized_answer": gold_span.normalized_answer,
                            "is_answerable": gold_span.is_answerable,
                        }
                    )

    # Save gold set
    df_gold = pd.DataFrame(gold_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    gold_path = output_dir / "gold_spans.parquet"
    df_gold.to_parquet(gold_path, index=False)

    log.msg("gold_set_saved", path=str(gold_path), rows=len(df_gold))

    # Print resolution table
    log.msg("category_resolution_summary")
    for category in sorted(categories):
        if category in category_resolution:
            res = category_resolution[category]
            rate = (res["success"] / res["total"] * 100) if res["total"] > 0 else 0
            if rate < 80:
                log.warning(
                    "category_below_threshold",
                    category=category,
                    rate=f"{rate:.1f}%",
                )
            else:
                log.msg("category_ok", category=category, rate=f"{rate:.1f}%")

    # Check overall threshold (≥92%)
    total_success = sum(r["success"] for r in category_resolution.values())
    total = sum(r["total"] for r in category_resolution.values())
    overall_rate = (total_success / total * 100) if total > 0 else 0

    log.msg("overall_resolution", rate=f"{overall_rate:.1f}%")

    if overall_rate < 92:
        log.error("resolution_below_threshold", rate=f"{overall_rate:.1f}%", threshold="92%")
        return 1

    log.msg("build_gold_complete", success=True)
    return 0


def main() -> int:
    """Main entry point."""
    data_dir = Path("data/raw/CUAD_v1")
    contracts_path = Path("data/processed/contracts.parquet")
    chunks_path = Path("data/processed/chunks_child.parquet")
    output_dir = Path("data/processed")

    if not data_dir.exists():
        log.error("data_dir_not_found", path=str(data_dir))
        return 1

    if not contracts_path.exists():
        log.error("contracts_not_found", path=str(contracts_path))
        return 1

    if not chunks_path.exists():
        log.error("chunks_not_found", path=str(chunks_path))
        return 1

    try:
        return build_gold_set(data_dir, contracts_path, chunks_path, output_dir)
    except Exception as e:
        log.exception("build_gold_failed", error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
