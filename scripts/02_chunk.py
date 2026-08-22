#!/usr/bin/env python
"""Create parent/child chunks (§4.2, stage 2)."""

import sys
import warnings
from pathlib import Path

# Suppress NLTK directory warnings
warnings.filterwarnings("ignore", message=".*NLTK will not authorize.*")

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.data.chunker import ChunkBuilder
from legal_rag.data.taxonomy import ALL_CATEGORIES
from legal_rag.logging import get_logger

log = get_logger(__name__)


def chunk_contracts(input_path: Path, output_dir: Path) -> int:
    """Chunk all contracts into parent/child hierarchy."""
    log.msg("chunking_start")

    if not input_path.exists():
        log.error("input_not_found", path=str(input_path))
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load contracts
    df_contracts = pd.read_parquet(input_path)
    log.msg("loaded_contracts", count=len(df_contracts))

    builder = ChunkBuilder()
    parent_chunks = []
    child_chunks = []

    for idx, row in df_contracts.iterrows():
        contract_id = row["contract_id"]
        document_name = row["document_name"]
        contract_type = row["contract_type"]
        cleaned_text = row["cleaned_text"]

        if (idx + 1) % 20 == 0 or idx == 0:
            print(f"📄 Processing contract {idx + 1}/{len(df_contracts)}: {contract_id[:50]}")

        log.msg("chunking_contract", idx=idx + 1, total=len(df_contracts), contract_id=contract_id)

        try:
            # Build parent chunks
            parents = builder.build_parent_chunks(contract_id, document_name, contract_type, cleaned_text)

            for parent in parents:
                parent_chunks.append(
                    {
                        "parent_id": parent.chunk_id,
                        "chunk_id": parent.chunk_id,
                        "contract_id": parent.contract_id,
                        "text": parent.display_text,
                        "n_tokens": parent.n_tokens,
                    }
                )

                # Build child chunks from this parent
                children = builder.build_child_chunks(
                    parent.display_text, parent.chunk_id, contract_id, document_name, parent_char_start=parent.char_start
                )
                child_chunks.extend([
                    {
                        "chunk_id": child.chunk_id,
                        "parent_id": child.parent_id,
                        "contract_id": child.contract_id,
                        "document_name": child.document_name,
                        "section_path": child.section_path,
                        "heading": child.heading,
                        "display_text": child.display_text,
                        "embed_text": child.embed_text,
                        "char_start": child.char_start,
                        "char_end": child.char_end,
                        "n_tokens": child.n_tokens,
                        "position_pct": child.position_pct,
                        "referenced_terms": "|".join(child.referenced_terms),
                        "structure_quality": child.structure_quality,
                    }
                    for child in children
                ])

        except Exception as e:
            log.exception("chunking_error", contract_id=contract_id, error=str(e))
            continue

    # Save chunks
    df_parents = pd.DataFrame(parent_chunks)
    df_children = pd.DataFrame(child_chunks)

    parent_path = output_dir / "chunks_parent.parquet"
    children_path = output_dir / "chunks_child.parquet"

    df_parents.to_parquet(parent_path, index=False)
    df_children.to_parquet(children_path, index=False)

    print("\n" + "="*60)
    print("✅ Chunking Complete!")
    print("="*60)
    print(f"Parent chunks: {len(df_parents)}")
    print(f"Child chunks: {len(df_children)}")
    print(f"Avg child tokens: {int(df_children['n_tokens'].mean())}")
    print(f"Saved to: {children_path}")
    print("="*60 + "\n")

    log.msg(
        "chunking_complete",
        parent_chunks=len(df_parents),
        child_chunks=len(df_children),
        avg_child_tokens=int(df_children["n_tokens"].mean()),
    )

    # Validate: no leakage (§4.2 warning)
    # Check that no chunk metadata contains gold labels
    suspicious_cols = [col for col in df_children.columns if any(x in col.lower() for x in ["gold", "label", "answer", "category_true"])]
    if suspicious_cols:
        log.error("leakage_warning", suspicious_columns=suspicious_cols)
        return 1

    log.msg("chunking_success")
    return 0


def main() -> int:
    """Main entry point."""
    input_path = Path("data/processed/contracts.parquet")
    output_dir = Path("data/processed")

    return chunk_contracts(input_path, output_dir)


if __name__ == "__main__":
    sys.exit(main())
