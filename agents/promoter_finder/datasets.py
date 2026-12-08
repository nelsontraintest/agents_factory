"""Input dataset registry, CSV loading, and validation for the Promoter Finder."""

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

MAX_EXAMPLES = 3
# A graph needs customers plus at least one source of relationships.
ACTIVITY_DATASETS = ("payme_transfers", "card_transactions")
# Money columns; a negative value is a refund or an error, so the row is skipped.
AMOUNT_COLUMN = "amount"


def _parse_datetime(text: str) -> datetime:
    """Parse ISO 8601 text; times with a zone become naive UTC so all rows compare."""
    value = datetime.fromisoformat(text)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


PARSERS: dict[str, Callable[[str], Any]] = {
    "text": str,
    "int": int,
    "float": float,
    "datetime": _parse_datetime,
}


@dataclass(frozen=True)
class ColumnSpec:
    """One column of an input file."""

    name: str
    kind: str
    required: bool
    description: str
    example: str


@dataclass(frozen=True)
class DatasetSpec:
    """One input file: its columns, key, references, and the graph parts it creates."""

    name: str
    file_name: str
    description: str
    required: bool
    columns: list[ColumnSpec]
    key: str | None
    references: dict[str, str]
    creates: list[str]


@dataclass
class DatasetIssue:
    """A problem found while loading one dataset."""

    dataset: str
    level: str
    message: str
    examples: list[str]


@dataclass
class LoadedDatasets:
    """Typed rows per dataset, the issues found, and the folder they came from."""

    tables: dict[str, list[dict[str, Any]]]
    issues: list[DatasetIssue]
    source_folder: Path

    @property
    def ok(self) -> bool:
        """True when nothing is an error and customers plus an activity file loaded."""
        has_error = any(issue.level == "error" for issue in self.issues)
        has_activity = any(name in self.tables for name in ACTIVITY_DATASETS)
        return not has_error and "customers" in self.tables and has_activity


def parse_dataset_specs(raw: dict[str, Any]) -> dict[str, DatasetSpec]:
    """Turn the config.yaml datasets section into DatasetSpecs keyed by name."""
    specs: dict[str, DatasetSpec] = {}
    for name, item in raw.items():
        columns = [ColumnSpec(**column) for column in item["columns"]]
        unknown = sorted({column.kind for column in columns} - set(PARSERS))
        if unknown:
            raise ValueError(f"Dataset '{name}' uses unknown column kinds {unknown}.")
        specs[name] = DatasetSpec(
            name=name,
            file_name=item["file_name"],
            description=item["description"],
            required=bool(item["required"]),
            columns=columns,
            key=item.get("key"),
            references=dict(item.get("references") or {}),
            creates=list(item["creates"]),
        )
    return specs


def load_datasets(folder: Path, specs: dict[str, DatasetSpec]) -> LoadedDatasets:
    """Read and validate every dataset file found in folder."""
    tables: dict[str, list[dict[str, Any]]] = {}
    issues: list[DatasetIssue] = []

    # Step 1: Parse each file that exists into typed rows, noting shape problems.
    for spec in specs.values():
        path = folder / spec.file_name
        if not path.exists():
            if spec.required:
                issues.append(DatasetIssue(spec.name, "error", f"{spec.file_name} is missing.", []))
            continue
        rows = _read_table(path, spec, issues)
        if rows is not None:
            tables[spec.name] = rows

    # Step 2: A graph needs at least one file that links people together.
    if not any(name in tables for name in ACTIVITY_DATASETS):
        files = " or ".join(specs[name].file_name for name in ACTIVITY_DATASETS)
        issues.append(DatasetIssue("activity", "error", f"Provide {files} (or both).", []))

    # Step 3: Skip rows that point at unknown customers or carry negative amounts.
    for name, rows in tables.items():
        tables[name] = _drop_unusable_rows(specs[name], rows, tables, issues)
    return LoadedDatasets(tables=tables, issues=issues, source_folder=folder)


def _read_table(
    path: Path,
    spec: DatasetSpec,
    issues: list[DatasetIssue],
) -> list[dict[str, Any]] | None:
    """Parse one CSV into typed rows, or return None if its shape is unusable."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = [name.strip().lower() for name in reader.fieldnames or []]
        reader.fieldnames = header
        raw_rows = list(reader)

    level = "error" if spec.required else "warning"
    if not raw_rows:
        issues.append(DatasetIssue(spec.name, level, f"{spec.file_name} has no data rows.", []))
        return None
    missing = [c.name for c in spec.columns if c.required and c.name not in header]
    if missing:
        message = f"{spec.file_name} is missing required columns: {', '.join(missing)}."
        issues.append(DatasetIssue(spec.name, "error", message, [f"header: {','.join(header)}"]))
        return None

    rows = _parse_rows(raw_rows, spec, issues)
    if spec.key:
        _check_unique_key(rows, spec, issues)
    return rows


def _parse_rows(
    raw_rows: list[dict[str, str]],
    spec: DatasetSpec,
    issues: list[DatasetIssue],
) -> list[dict[str, Any]]:
    """Convert text cells to each column's kind; report and drop rows that fail."""
    bad_cells: dict[str, list[str]] = {}
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(raw_rows, start=2):  # line 1 is the header
        row: dict[str, Any] = {}
        for column in spec.columns:
            text = (raw.get(column.name) or "").strip()
            if not text and not column.required:
                row[column.name] = None
                continue
            try:
                if not text:
                    raise ValueError("empty")
                row[column.name] = PARSERS[column.kind](text)
            except ValueError:
                bad_cells.setdefault(column.name, []).append(f"row {line_number}: '{text}'")
        if len(row) == len(spec.columns):
            rows.append(row)

    for name, cells in bad_cells.items():
        kind = next(column.kind for column in spec.columns if column.name == name)
        message = f"{len(cells)} rows have a missing or bad {kind} in '{name}'."
        issues.append(DatasetIssue(spec.name, "error", message, cells[:MAX_EXAMPLES]))
    return rows


def _check_unique_key(
    rows: list[dict[str, Any]],
    spec: DatasetSpec,
    issues: list[DatasetIssue],
) -> None:
    """Report key values that appear more than once."""
    counts = Counter(row[spec.key] for row in rows)
    duplicates = sorted(value for value, count in counts.items() if count > 1)
    if duplicates:
        message = f"{len(duplicates)} {spec.key} values appear more than once."
        issues.append(DatasetIssue(spec.name, "error", message, duplicates[:MAX_EXAMPLES]))


def _drop_unusable_rows(
    spec: DatasetSpec,
    rows: list[dict[str, Any]],
    tables: dict[str, list[dict[str, Any]]],
    issues: list[DatasetIssue],
) -> list[dict[str, Any]]:
    """Return rows whose references resolve and whose amount is not negative."""
    kept = rows
    for column, target in spec.references.items():
        target_table, target_column = target.split(".")
        if target_table not in tables:
            continue
        known = {row[target_column] for row in tables[target_table]}
        unknown = [row for row in kept if row[column] not in known]
        if unknown:
            examples = sorted({str(row[column]) for row in unknown})[:MAX_EXAMPLES]
            message = f"{len(unknown)} rows have a {column} not in {target}; skipped."
            issues.append(DatasetIssue(spec.name, "warning", message, examples))
            kept = [row for row in kept if row[column] in known]

    if any(column.name == AMOUNT_COLUMN for column in spec.columns):
        negative = [row for row in kept if row[AMOUNT_COLUMN] < 0]
        if negative:
            examples = [str(row.get(spec.key or AMOUNT_COLUMN)) for row in negative]
            message = f"{len(negative)} rows have a negative amount; skipped."
            issues.append(DatasetIssue(spec.name, "warning", message, examples[:MAX_EXAMPLES]))
            kept = [row for row in kept if row[AMOUNT_COLUMN] >= 0]
    return kept
