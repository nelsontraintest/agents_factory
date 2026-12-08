"""Unit tests for the Retail Banking TMD reminder book and tools."""

from datetime import date, timedelta
from pathlib import Path

import agents.tmd_reminder.tools as tmd_tools
from agents.tmd_reminder.tmd_book import TmdBook


def test_list_upcoming_only_includes_window(tmp_path: Path) -> None:
    """Upcoming filter returns deposits inside the day window only."""
    book = TmdBook(tmp_path / "tmd.db")
    today = date(2026, 11, 27)
    soon = (today + timedelta(days=5)).isoformat()
    later = (today + timedelta(days=40)).isoformat()
    book.add_deposit("A", "R1", "HKD", 1000, 3.0, 3, today.isoformat(), soon, "")
    book.add_deposit("B", "R2", "HKD", 2000, 3.0, 3, today.isoformat(), later, "")

    upcoming = book.list_upcoming(within_days=14, today=today)
    assert len(upcoming) == 1
    assert upcoming[0]["customer_name"] == "A"


def test_mark_reminded_sets_timestamp(tmp_path: Path) -> None:
    """mark_reminded writes last_reminded_at for the deposit."""
    book = TmdBook(tmp_path / "tmd.db")
    today = date.today().isoformat()
    saved = book.add_deposit("C", "R3", "USD", 5000, 4.0, 6, today, today, "note")
    updated = book.mark_reminded(saved["deposit_id"])
    assert updated is not None
    assert updated["last_reminded_at"]


def test_tools_add_list_and_draft(tmp_path: Path, monkeypatch) -> None:
    """Tool wrappers can add a deposit, list the book, and draft a script."""
    db_file = tmp_path / "tmd_tools.db"
    monkeypatch.setattr(tmd_tools, "DB_FILE", db_file)

    saved = tmd_tools.add_tmd_deposit(
        customer_name="Demo Customer",
        customer_ref="CUS-9",
        currency="HKD",
        principal=100000,
        rate_pct=3.5,
        tenor_months=6,
        start_date="2026-01-01",
        maturity_date="2026-07-01",
        notes="unit test",
    )
    assert saved["status"] == "saved"
    deposit_id = saved["deposit"]["deposit_id"]

    book = tmd_tools.list_tmd_book()
    assert book["count"] >= 1

    draft = tmd_tools.draft_renewal_reminder(deposit_id)
    assert "renew" in draft["reminder_script"].lower()
    assert "Demo Customer" in draft["reminder_script"]
