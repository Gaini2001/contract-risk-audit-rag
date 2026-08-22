"""SQLite storage for parents, gold spans, and metadata (§4.3)."""

import sqlite3
from pathlib import Path
from typing import List, Optional

from legal_rag.logging import get_logger

log = get_logger(__name__)


class SQLiteStore:
    """SQLite database for structured data."""

    def __init__(self, db_path: Path) -> None:
        """Initialize SQLite store."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        self._init_schema()

        log.msg("sqlite_init", db_path=str(self.db_path))

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        cursor = self.conn.cursor()

        # Parents table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY,
                contract_id TEXT NOT NULL,
                text TEXT NOT NULL,
                n_tokens INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # Gold spans table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS gold_spans (
                query_id TEXT PRIMARY KEY,
                contract_id TEXT NOT NULL,
                category TEXT NOT NULL,
                gold_spans_start INTEGER,
                gold_spans_end INTEGER,
                gold_chunk_ids TEXT,
                gold_parent_ids TEXT,
                normalized_answer TEXT,
                is_answerable BOOLEAN DEFAULT TRUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # Evaluation runs table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id TEXT PRIMARY KEY,
                config_hash TEXT,
                config_json TEXT,
                metrics_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # Traces table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                session_id TEXT,
                query TEXT,
                span_tree_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        self.conn.commit()

    def insert_parents_batch(self, parents: List[dict]) -> None:
        """Insert parent chunks in batch."""
        cursor = self.conn.cursor()

        cursor.executemany(
            """
            INSERT OR REPLACE INTO parents (parent_id, contract_id, text, n_tokens)
            VALUES (:parent_id, :contract_id, :text, :n_tokens)
        """,
            parents,
        )

        self.conn.commit()

        log.msg("parents_inserted", count=len(parents))

    def insert_gold_spans_batch(self, gold_spans: List[dict]) -> None:
        """Insert gold spans in batch."""
        cursor = self.conn.cursor()

        cursor.executemany(
            """
            INSERT OR REPLACE INTO gold_spans
            (query_id, contract_id, category, gold_spans_start, gold_spans_end,
             gold_chunk_ids, gold_parent_ids, normalized_answer, is_answerable)
            VALUES
            (:query_id, :contract_id, :category, :gold_spans_start, :gold_spans_end,
             :gold_chunk_ids, :gold_parent_ids, :normalized_answer, :is_answerable)
        """,
            gold_spans,
        )

        self.conn.commit()

        log.msg("gold_spans_inserted", count=len(gold_spans))

    def list_contracts(self) -> List[str]:
        """List distinct contract IDs."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT DISTINCT contract_id FROM parents ORDER BY contract_id")
        rows = cursor.fetchall()
        return [row[0] for row in rows]

    def get_parent(self, parent_id: str) -> Optional[dict]:
        """Get a parent chunk by ID (supports parent_id, child_id, or contract_id)."""
        cursor = self.conn.cursor()
        
        # 1. Direct parent_id lookup
        cursor.execute("SELECT * FROM parents WHERE parent_id = ?", (parent_id,))
        row = cursor.fetchone()
        
        # 2. If child_id passed (e.g. CONTRACT__c0001), convert to parent ID format
        if not row and "__c" in parent_id:
            formatted_p_id = parent_id.rsplit("__c", 1)[0] + "__p0000"
            cursor.execute("SELECT * FROM parents WHERE parent_id = ?", (formatted_p_id,))
            row = cursor.fetchone()
            
        # 3. Fallback to contract_id search
        if not row:
            contract_key = parent_id.split("__")[0]
            cursor.execute("SELECT * FROM parents WHERE contract_id = ? LIMIT 1", (contract_key,))
            row = cursor.fetchone()
            
        return dict(row) if row else None

    def get_gold_span(self, query_id: str) -> Optional[dict]:
        """Get a gold span by query ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM gold_spans WHERE query_id = ?", (query_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_gold_spans_by_contract(self, contract_id: str) -> List[dict]:
        """Get all gold spans for a contract."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM gold_spans WHERE contract_id = ?", (contract_id,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def get_gold_spans_by_category(self, category: str) -> List[dict]:
        """Get all gold spans for a category."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM gold_spans WHERE category = ?", (category,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def insert_eval_run(self, run_id: str, config_hash: str, config_json: str, metrics_json: str) -> None:
        """Insert an evaluation run."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO eval_runs (run_id, config_hash, config_json, metrics_json)
            VALUES (?, ?, ?, ?)
        """,
            (run_id, config_hash, config_json, metrics_json),
        )
        self.conn.commit()

    def insert_trace(self, trace_id: str, session_id: str, query: str, span_tree_json: str) -> None:
        """Insert a trace."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO traces (trace_id, session_id, query, span_tree_json)
            VALUES (?, ?, ?, ?)
        """,
            (trace_id, session_id, query, span_tree_json),
        )
        self.conn.commit()

    def close(self) -> None:
        """Close database connection."""
        self.conn.close()

    def __del__(self) -> None:
        """Ensure connection is closed."""
        try:
            self.conn.close()
        except Exception:
            pass
