"""
POS transaction loading and persistence utilities for the Store Intelligence pipeline.

Hackathon dataset reality:
    - A shared pos_transactions.csv is provided with the sample data.
    - POS records are used by the API to correlate billing-zone presence with
      purchases using a configurable time window, default 5 minutes.

This module provides enterprise-grade utilities to:
    - Discover the shared POS CSV from app.config settings.
    - Load CSV files with tolerant column-name normalization.
    - Validate POS rows through app.schemas.POSTransactionIn.
    - Persist POS rows into SQLite with idempotency by (store_id, transaction_id).
    - Return structured import summaries for logs, tests, and smoke validation.
    - Never fabricate POS transactions. If a CSV is missing or invalid, the
      caller gets explicit warnings/errors.

Expected canonical POS fields:
    store_id, transaction_id, timestamp, basket_value_inr

Supported alternate headers are intentionally included because hackathon sample
CSV files may use minor naming variations such as transaction_ts or basket_value.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger
from app.models import POSTransaction
from app.schemas import POSTransactionIn, datetime_to_z, normalize_utc_datetime

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Column normalization
# -----------------------------------------------------------------------------

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "store_id": (
        "store_id",
        "store",
        "storeid",
        "store_code",
        "store_number",
        "location_id",
    ),
    "transaction_id": (
        "transaction_id",
        "transactionid",
        "txn_id",
        "tx_id",
        "receipt_id",
        "bill_id",
        "order_id",
    ),
    "timestamp": (
        "timestamp",
        "transaction_timestamp",
        "transaction_ts",
        "txn_timestamp",
        "txn_time",
        "time",
        "datetime",
        "date_time",
    ),
    "basket_value_inr": (
        "basket_value_inr",
        "basket_value",
        "amount_inr",
        "amount",
        "total_amount",
        "total_value",
        "sale_value",
        "value_inr",
    ),
}


def normalize_header_name(value: str) -> str:
    """Normalize CSV header for matching."""
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def build_header_mapping(headers: Iterable[str]) -> dict[str, str]:
    """
    Map canonical field names to actual CSV headers.

    Raises:
        ValueError if a required canonical field cannot be mapped.
    """
    normalized_to_actual = {normalize_header_name(header): header for header in headers}
    mapping: dict[str, str] = {}
    missing: list[str] = []

    for canonical, aliases in COLUMN_ALIASES.items():
        actual = None
        for alias in aliases:
            normalized_alias = normalize_header_name(alias)
            if normalized_alias in normalized_to_actual:
                actual = normalized_to_actual[normalized_alias]
                break
        if actual is None:
            missing.append(canonical)
        else:
            mapping[canonical] = actual

    if missing:
        raise ValueError(
            "POS CSV is missing required column(s): "
            + ", ".join(missing)
            + ". Supported canonical columns are store_id, transaction_id, timestamp, basket_value_inr."
        )
    return mapping


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass(slots=True)
class POSImportFailure:
    """One POS row import failure."""

    row_number: int
    transaction_id: str | None
    message: str
    field: str | None = None
    raw_row: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_number": self.row_number,
            "transaction_id": self.transaction_id,
            "message": self.message,
            "field": self.field,
            "raw_row": self.raw_row,
        }


@dataclass(slots=True)
class POSImportSummary:
    """Summary of a POS CSV import."""

    source_file: str
    requested_count: int = 0
    valid_count: int = 0
    inserted_count: int = 0
    duplicate_count: int = 0
    failed_count: int = 0
    store_ids: set[str] = field(default_factory=set)
    failures: list[POSImportFailure] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.failed_count == 0

    def add_failure(self, failure: POSImportFailure) -> None:
        self.failed_count += 1
        if len(self.failures) < 100:
            self.failures.append(failure)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "source_file": self.source_file,
            "requested_count": self.requested_count,
            "valid_count": self.valid_count,
            "inserted_count": self.inserted_count,
            "duplicate_count": self.duplicate_count,
            "failed_count": self.failed_count,
            "store_ids": sorted(self.store_ids),
            "warnings": self.warnings,
            "failures": [failure.to_dict() for failure in self.failures],
            "generated_at": datetime_to_z(datetime.now(timezone.utc)),
        }


# -----------------------------------------------------------------------------
# Parsing helpers
# -----------------------------------------------------------------------------

def resolve_pos_csv_path(path: str | Path | None = None) -> Path:
    """Return POS CSV path, defaulting to configured shared dataset file."""
    if path is not None:
        return Path(path).expanduser().resolve()
    return settings.pos_transactions_path


def parse_basket_value(value: Any) -> float:
    """Parse INR basket amount from CSV value."""
    if value is None:
        raise ValueError("basket_value_inr is required")
    text = str(value).strip()
    if not text:
        raise ValueError("basket_value_inr cannot be empty")
    cleaned = text.replace(",", "").replace("₹", "").replace("INR", "").strip()
    return float(cleaned)


def parse_timestamp(value: Any) -> datetime:
    """Parse POS timestamp into UTC datetime."""
    if value is None:
        raise ValueError("timestamp is required")
    return normalize_utc_datetime(str(value).strip())


def normalize_pos_row(raw_row: dict[str, Any], mapping: dict[str, str], source_file: str) -> dict[str, Any]:
    """Convert raw CSV row to canonical POS row dict."""
    canonical = {
        "store_id": str(raw_row.get(mapping["store_id"], "")).strip(),
        "transaction_id": str(raw_row.get(mapping["transaction_id"], "")).strip(),
        "timestamp": parse_timestamp(raw_row.get(mapping["timestamp"])),
        "basket_value_inr": parse_basket_value(raw_row.get(mapping["basket_value_inr"])),
        "source_file": source_file,
    }
    return canonical


def read_pos_csv(path: str | Path | None = None) -> tuple[list[POSTransactionIn], POSImportSummary]:
    """
    Read and validate POS CSV rows without persisting.

    Returns:
        (valid_transactions, import_summary)
    """
    csv_path = resolve_pos_csv_path(path)
    summary = POSImportSummary(source_file=str(csv_path))

    if not csv_path.exists():
        summary.warnings.append(f"POS CSV not found: {csv_path}")
        logger.warning("pos_csv_not_found", extra={"path": str(csv_path)})
        return [], summary

    valid: list[POSTransactionIn] = []

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                summary.warnings.append("POS CSV has no header row")
                return [], summary

            try:
                mapping = build_header_mapping(reader.fieldnames)
            except ValueError as exc:
                summary.add_failure(
                    POSImportFailure(
                        row_number=0,
                        transaction_id=None,
                        message=str(exc),
                        field="header",
                    )
                )
                return [], summary

            for row_number, raw_row in enumerate(reader, start=2):
                summary.requested_count += 1
                transaction_id = raw_row.get(mapping.get("transaction_id", "")) if mapping else None
                try:
                    normalized = normalize_pos_row(raw_row, mapping, source_file=str(csv_path))
                    transaction = POSTransactionIn.model_validate(normalized)
                    valid.append(transaction)
                    summary.valid_count += 1
                    summary.store_ids.add(transaction.store_id)
                except ValidationError as exc:
                    for error in exc.errors():
                        loc = error.get("loc") or []
                        summary.add_failure(
                            POSImportFailure(
                                row_number=row_number,
                                transaction_id=str(transaction_id) if transaction_id else None,
                                message=str(error.get("msg", "POS row validation failed")),
                                field=".".join(str(part) for part in loc) if loc else None,
                                raw_row=dict(raw_row),
                            )
                        )
                except Exception as exc:
                    summary.add_failure(
                        POSImportFailure(
                            row_number=row_number,
                            transaction_id=str(transaction_id) if transaction_id else None,
                            message=str(exc),
                            raw_row=dict(raw_row),
                        )
                    )

    except UnicodeDecodeError:
        # Retry common Windows encoding if UTF-8-sig fails.
        return read_pos_csv_with_encoding(csv_path, "cp1252")
    except Exception as exc:
        summary.add_failure(
            POSImportFailure(row_number=0, transaction_id=None, message=f"Failed to read POS CSV: {exc}")
        )

    logger.info(
        "pos_csv_read_complete",
        extra={
            "source_file": str(csv_path),
            "requested_count": summary.requested_count,
            "valid_count": summary.valid_count,
            "failed_count": summary.failed_count,
            "store_ids": sorted(summary.store_ids),
        },
    )
    return valid, summary


def read_pos_csv_with_encoding(path: Path, encoding: str) -> tuple[list[POSTransactionIn], POSImportSummary]:
    """Read POS CSV with explicit fallback encoding."""
    summary = POSImportSummary(source_file=str(path))
    summary.warnings.append(f"UTF-8 read failed; retried with {encoding}")
    valid: list[POSTransactionIn] = []

    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                summary.warnings.append("POS CSV has no header row")
                return [], summary
            mapping = build_header_mapping(reader.fieldnames)
            for row_number, raw_row in enumerate(reader, start=2):
                summary.requested_count += 1
                transaction_id = raw_row.get(mapping.get("transaction_id", ""))
                try:
                    normalized = normalize_pos_row(raw_row, mapping, source_file=str(path))
                    transaction = POSTransactionIn.model_validate(normalized)
                    valid.append(transaction)
                    summary.valid_count += 1
                    summary.store_ids.add(transaction.store_id)
                except Exception as exc:
                    summary.add_failure(
                        POSImportFailure(
                            row_number=row_number,
                            transaction_id=str(transaction_id) if transaction_id else None,
                            message=str(exc),
                            raw_row=dict(raw_row),
                        )
                    )
    except Exception as exc:
        summary.add_failure(POSImportFailure(row_number=0, transaction_id=None, message=str(exc)))

    return valid, summary


# -----------------------------------------------------------------------------
# Persistence helpers
# -----------------------------------------------------------------------------

def existing_pos_keys(db: Session, transactions: list[POSTransactionIn]) -> set[tuple[str, str]]:
    """Return existing (store_id, transaction_id) keys."""
    if not transactions:
        return set()

    existing: set[tuple[str, str]] = set()
    # Simpler and portable for hackathon scale.
    store_ids = sorted({txn.store_id for txn in transactions})
    rows = db.execute(select(POSTransaction).where(POSTransaction.store_id.in_(store_ids))).scalars().all()
    for row in rows:
        existing.add((row.store_id, row.transaction_id))
    return existing


def to_orm(transaction: POSTransactionIn) -> POSTransaction:
    """Convert validated POS transaction to ORM row."""
    return POSTransaction(
        store_id=transaction.store_id,
        transaction_id=transaction.transaction_id,
        timestamp=transaction.timestamp,
        basket_value_inr=transaction.basket_value_inr,
        source_file=transaction.source_file,
    )


def import_pos_transactions(
    *,
    db: Session,
    path: str | Path | None = None,
    commit: bool = True,
) -> POSImportSummary:
    """
    Load POS CSV and persist rows idempotently.

    Duplicate rows are counted, not treated as failures. This allows repeated
    pipeline/API startup imports without corrupting conversion metrics.
    """
    transactions, summary = read_pos_csv(path)
    if not transactions:
        return summary

    try:
        existing = existing_pos_keys(db, transactions)
        for transaction in transactions:
            key = (transaction.store_id, transaction.transaction_id)
            if key in existing:
                summary.duplicate_count += 1
                continue
            db.add(to_orm(transaction))
            summary.inserted_count += 1
            existing.add(key)

        if commit:
            db.commit()

    except IntegrityError as exc:
        db.rollback()
        logger.warning("pos_import_integrity_error_retrying", extra={"error": str(exc)})
        return retry_import_after_integrity_error(db=db, transactions=transactions, summary=summary, commit=commit)
    except OperationalError as exc:
        db.rollback()
        logger.exception("pos_import_database_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("pos_import_database_error")
        raise DatabaseUnavailableError("Failed to import POS transactions.", original_error=exc) from exc

    logger.info("pos_import_complete", extra=summary.to_dict())
    return summary


def retry_import_after_integrity_error(
    *,
    db: Session,
    transactions: list[POSTransactionIn],
    summary: POSImportSummary,
    commit: bool,
) -> POSImportSummary:
    """Retry POS import after a unique-constraint race condition."""
    summary.inserted_count = 0
    summary.duplicate_count = 0
    existing = existing_pos_keys(db, transactions)
    try:
        for transaction in transactions:
            key = (transaction.store_id, transaction.transaction_id)
            if key in existing:
                summary.duplicate_count += 1
                continue
            db.add(to_orm(transaction))
            summary.inserted_count += 1
            existing.add(key)
        if commit:
            db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseUnavailableError("Failed to import POS transactions after retry.", original_error=exc) from exc
    return summary


# -----------------------------------------------------------------------------
# Query helpers used by smoke tests/pipeline diagnostics
# -----------------------------------------------------------------------------

def get_pos_summary(db: Session) -> dict[str, Any]:
    """Return high-level POS table summary."""
    rows = db.execute(select(POSTransaction)).scalars().all()
    by_store: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = by_store.setdefault(
            row.store_id,
            {
                "transaction_count": 0,
                "total_basket_value_inr": 0.0,
                "first_timestamp": None,
                "last_timestamp": None,
            },
        )
        item["transaction_count"] += 1
        item["total_basket_value_inr"] += float(row.basket_value_inr or 0.0)
        ts = row.timestamp
        if item["first_timestamp"] is None or ts < item["first_timestamp"]:
            item["first_timestamp"] = ts
        if item["last_timestamp"] is None or ts > item["last_timestamp"]:
            item["last_timestamp"] = ts

    for item in by_store.values():
        item["total_basket_value_inr"] = round(item["total_basket_value_inr"], 2)
        item["first_timestamp"] = datetime_to_z(item["first_timestamp"])
        item["last_timestamp"] = datetime_to_z(item["last_timestamp"])

    return {
        "total_transactions": len(rows),
        "stores": by_store,
    }


def write_pos_import_report(summary: POSImportSummary, output_path: str | Path | None = None) -> Path:
    """Write import summary JSON report for audit/debugging."""
    path = Path(output_path) if output_path else settings.output_dir / "pos_import_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("pos_import_report_written", extra={"output_path": str(path)})
    return path
