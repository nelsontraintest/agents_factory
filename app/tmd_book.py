"""Local SQLite book of customer Time Deposit (TMD) records for RMs."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Any
import uuid


class TmdBook:
    """Store and query TMD deposits for one RM's local reminder book."""

    def __init__(self, database_file: Path) -> None:
        """Create the database file/table on first use."""
        self._database_file = database_file
        self._database_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_table()

    def add_deposit(
        self,
        customer_name: str,
        customer_ref: str,
        currency: str,
        principal: float,
        rate_pct: float,
        tenor_months: int,
        start_date: str,
        maturity_date: str,
        notes: str,
    ) -> dict[str, Any]:
        """Insert one active TMD and return the saved record."""
        deposit_id = f"dep-{uuid.uuid4().hex[:8]}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO deposits (
                    deposit_id, customer_name, customer_ref, currency, principal,
                    rate_pct, tenor_months, start_date, maturity_date, notes,
                    status, last_reminded_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?)
                """,
                (
                    deposit_id,
                    customer_name,
                    customer_ref,
                    currency.upper(),
                    principal,
                    rate_pct,
                    tenor_months,
                    start_date,
                    maturity_date,
                    notes,
                    self._now_iso(),
                ),
            )
        record = self.get_deposit(deposit_id)
        assert record is not None
        return record

    def list_all_active(self) -> list[dict[str, Any]]:
        """Return all active deposits sorted by maturity date ascending."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM deposits
                WHERE status = 'active'
                ORDER BY maturity_date ASC
                """
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def list_upcoming(self, within_days: int, today: date | None = None) -> list[dict[str, Any]]:
        """Return active deposits maturing between today and today+within_days."""
        anchor = today or date.today()
        end = anchor + timedelta(days=within_days)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM deposits
                WHERE status = 'active'
                  AND maturity_date >= ?
                  AND maturity_date <= ?
                ORDER BY maturity_date ASC
                """,
                (anchor.isoformat(), end.isoformat()),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_deposit(self, deposit_id: str) -> dict[str, Any] | None:
        """Load one deposit by ID, or None if missing."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM deposits WHERE deposit_id = ?",
                (deposit_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def mark_reminded(self, deposit_id: str) -> dict[str, Any] | None:
        """Stamp last_reminded_at for one deposit and return the updated row."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE deposits
                SET last_reminded_at = ?
                WHERE deposit_id = ?
                """,
                (self._now_iso(), deposit_id),
            )
        return self.get_deposit(deposit_id)

    def count_active(self) -> int:
        """Return how many active deposits are in the book."""
        with self._connect() as connection:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM deposits WHERE status = 'active'"
                ).fetchone()[0]
            )

    def seed_demo_if_empty(self) -> list[dict[str, Any]]:
        """Insert a few demo TMDs when the book is empty so demos work immediately."""
        if self.count_active() > 0:
            return []

        today = date.today()
        samples = [
            ("Chan Tai Man", "CUS-1001", "HKD", 500000.0, 3.8, 6, 20),
            ("Wong Mei Ling", "CUS-1002", "HKD", 200000.0, 3.2, 3, 7),
            ("Patel Raj", "CUS-1003", "USD", 80000.0, 4.1, 12, 45),
        ]
        created: list[dict[str, Any]] = []
        for name, ref, ccy, principal, rate, tenor, days_to_maturity in samples:
            maturity = today + timedelta(days=days_to_maturity)
            start = maturity - timedelta(days=tenor * 30)
            created.append(
                self.add_deposit(
                    customer_name=name,
                    customer_ref=ref,
                    currency=ccy,
                    principal=principal,
                    rate_pct=rate,
                    tenor_months=tenor,
                    start_date=start.isoformat(),
                    maturity_date=maturity.isoformat(),
                    notes="Demo sample for RM walkthrough",
                )
            )
        return created

    def _create_table(self) -> None:
        """Create the deposits table if it does not exist yet."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS deposits (
                    deposit_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    customer_ref TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    principal REAL NOT NULL,
                    rate_pct REAL NOT NULL,
                    tenor_months INTEGER NOT NULL,
                    start_date TEXT NOT NULL,
                    maturity_date TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_reminded_at TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with row factory for dict conversion."""
        connection = sqlite3.connect(self._database_file)
        connection.row_factory = sqlite3.Row
        return connection

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        """Convert one SQLite row into a plain JSON-friendly dictionary."""
        return {
            "deposit_id": row["deposit_id"],
            "customer_name": row["customer_name"],
            "customer_ref": row["customer_ref"],
            "currency": row["currency"],
            "principal": float(row["principal"]),
            "rate_pct": float(row["rate_pct"]),
            "tenor_months": int(row["tenor_months"]),
            "start_date": row["start_date"],
            "maturity_date": row["maturity_date"],
            "notes": row["notes"],
            "status": row["status"],
            "last_reminded_at": row["last_reminded_at"],
            "created_at": row["created_at"],
        }

    def _now_iso(self) -> str:
        """Return the current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()
