"""Tools for the TMD Maturity Reminder agent (Retail Banking RM)."""

from datetime import date, datetime
from pathlib import Path
from typing import Any

from agents.tmd_reminder.tmd_book import TmdBook
from app.config_loader import PROJECT_ROOT

DB_FILE = PROJECT_ROOT / "output" / "tmd_reminder.db"


def add_tmd_deposit(
    customer_name: str,
    customer_ref: str,
    currency: str,
    principal: float,
    rate_pct: float,
    tenor_months: int,
    start_date: str,
    maturity_date: str,
    notes: str = "",
) -> dict[str, Any]:
    """Save one customer's Time Deposit (TMD) details into the RM local book."""
    error = _validate_deposit_inputs(
        customer_name, customer_ref, currency, principal, rate_pct, tenor_months,
        start_date, maturity_date,
    )
    if error:
        return {"error": error}

    book = _book()
    record = book.add_deposit(
        customer_name=customer_name.strip(),
        customer_ref=customer_ref.strip(),
        currency=currency.strip(),
        principal=float(principal),
        rate_pct=float(rate_pct),
        tenor_months=int(tenor_months),
        start_date=start_date.strip(),
        maturity_date=maturity_date.strip(),
        notes=notes.strip(),
    )
    return {
        "status": "saved",
        "deposit": record,
        "card": _deposit_card(record, subtitle="Saved to TMD book"),
    }


def list_upcoming_maturities(within_days: int = 14) -> dict[str, Any]:
    """List active TMDs maturing within N days so the RM knows who to remind."""
    days = max(1, min(int(within_days), 365))
    book = _book()
    book.seed_demo_if_empty()
    upcoming = book.list_upcoming(days)
    cards = [_deposit_card(item, subtitle=f"Matures {item['maturity_date']}") for item in upcoming[:5]]
    return {
        "status": "ok",
        "within_days": days,
        "count": len(upcoming),
        "deposits": upcoming,
        "cards": cards,
        "card": {
            "title": "Upcoming TMD maturities",
            "subtitle": f"Next {days} days",
            "fields": {
                "Customers to remind": str(len(upcoming)),
                "Soonest": upcoming[0]["customer_name"] if upcoming else "None",
                "Soonest date": upcoming[0]["maturity_date"] if upcoming else "-",
            },
        },
    }


def draft_renewal_reminder(deposit_id: str) -> dict[str, Any]:
    """Draft a short renewal reminder script for the RM to call or message the customer."""
    clean_id = deposit_id.strip()
    if not clean_id:
        return {"error": "Please provide a deposit_id."}

    record = _book().get_deposit(clean_id)
    if record is None:
        return {"error": f"Deposit '{clean_id}' was not found."}

    script = _build_reminder_script(record)
    return {
        "status": "ok",
        "deposit": record,
        "reminder_script": script,
        "card": _deposit_card(record, subtitle="Renewal reminder draft ready"),
    }


def mark_customer_reminded(deposit_id: str) -> dict[str, Any]:
    """Mark that the RM already contacted this customer about TMD renewal."""
    clean_id = deposit_id.strip()
    if not clean_id:
        return {"error": "Please provide a deposit_id."}

    updated = _book().mark_reminded(clean_id)
    if updated is None:
        return {"error": f"Deposit '{clean_id}' was not found."}
    return {
        "status": "reminded",
        "deposit": updated,
        "card": _deposit_card(updated, subtitle="Marked as reminded"),
    }


def list_tmd_book() -> dict[str, Any]:
    """Show all active TMD records currently in the RM's local book."""
    book = _book()
    book.seed_demo_if_empty()
    deposits = book.list_all_active()
    return {
        "status": "ok",
        "count": len(deposits),
        "deposits": deposits,
        "card": {
            "title": "TMD book",
            "subtitle": f"{len(deposits)} active deposit(s)",
            "fields": {
                "Next maturity": deposits[0]["maturity_date"] if deposits else "-",
                "Next customer": deposits[0]["customer_name"] if deposits else "-",
            },
        },
    }


def _book() -> TmdBook:
    """Open the shared local TMD SQLite book."""
    return TmdBook(DB_FILE)


def _validate_deposit_inputs(
    customer_name: str,
    customer_ref: str,
    currency: str,
    principal: float,
    rate_pct: float,
    tenor_months: int,
    start_date: str,
    maturity_date: str,
) -> str | None:
    """Return an error message if required TMD fields are invalid."""
    if not customer_name.strip() or not customer_ref.strip():
        return "customer_name and customer_ref are required."
    if not currency.strip():
        return "currency is required (for example HKD or USD)."
    if float(principal) <= 0:
        return "principal must be greater than 0."
    if float(rate_pct) < 0:
        return "rate_pct cannot be negative."
    if int(tenor_months) <= 0:
        return "tenor_months must be at least 1."
    if not _is_iso_date(start_date) or not _is_iso_date(maturity_date):
        return "start_date and maturity_date must use YYYY-MM-DD."
    if maturity_date.strip() < start_date.strip():
        return "maturity_date cannot be before start_date."
    return None


def _is_iso_date(value: str) -> bool:
    """Return True when value is a valid YYYY-MM-DD date string."""
    try:
        datetime.strptime(value.strip(), "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _deposit_card(record: dict[str, Any], subtitle: str) -> dict[str, Any]:
    """Build a Playground rich card summarizing one TMD."""
    principal = f"{record['currency']} {record['principal']:,.0f}"
    return {
        "title": record["customer_name"],
        "subtitle": subtitle,
        "fields": {
            "Deposit ID": record["deposit_id"],
            "Ref": record["customer_ref"],
            "Principal": principal,
            "Rate": f"{record['rate_pct']}%",
            "Maturity": record["maturity_date"],
            "Reminded": record["last_reminded_at"] or "Not yet",
        },
    }


def _build_reminder_script(record: dict[str, Any]) -> str:
    """Create a concise RM talking script for TMD renewal outreach."""
    days_left = (date.fromisoformat(record["maturity_date"]) - date.today()).days
    timing = (
        f"in {days_left} day(s)"
        if days_left > 0
        else "today"
        if days_left == 0
        else f"{abs(days_left)} day(s) ago"
    )
    return (
        f"Hi {record['customer_name']}, this is your Relationship Manager. "
        f"Your {record['currency']} Time Deposit ({record['customer_ref']}) of "
        f"{record['principal']:,.0f} at {record['rate_pct']}% is due to mature "
        f"on {record['maturity_date']} ({timing}). "
        "Would you like me to help you renew it, or discuss other options before maturity?"
    )


TOOLS = [
    add_tmd_deposit,
    list_upcoming_maturities,
    draft_renewal_reminder,
    mark_customer_reminded,
    list_tmd_book,
]
