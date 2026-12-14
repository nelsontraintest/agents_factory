# TMD Maturity Reminder (Retail Banking RM)

## Goal
Help a Retail Banking Relationship Manager (RM) capture each customer's Time /
Term Deposit (TMD) details, see who is approaching maturity, and draft a short
renewal reminder so the RM can contact the customer in time.

## Tools
1. `add_tmd_deposit(customer_name, customer_ref, currency, principal, rate_pct, tenor_months, start_date, maturity_date, notes)` — Save one customer's TMD into the local book.
2. `list_upcoming_maturities(within_days)` — List active TMDs maturing within N days, sorted soonest-first.
3. `draft_renewal_reminder(deposit_id)` — Draft a polite call/WhatsApp script asking the customer to renew.
4. `mark_customer_reminded(deposit_id)` — Mark that the RM already contacted this customer about renewal.
5. `list_tmd_book()` — Show all active TMD records in the RM's local book.

## Storage & Memory
- Local data: `output/tmd_reminder.db` (SQLite deposits table)
- Cross-session memory (`builtin_tools: [memory]`): on — remember the RM's preferred contact channel / language style

## Example Prompts
- "Add a TMD for Chan Tai Man, ref CUS-1001, HKD 500000 at 3.8% for 6 months, start 2026-06-01, maturity 2026-12-01."
- "Which customers should I remind in the next 14 days?"
- "Draft a renewal reminder for deposit dep-..."

## Stretch Ideas
- Export today's call list as CSV
- Auto-suggest competitive renewal rate talking points
