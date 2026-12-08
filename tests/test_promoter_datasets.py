"""Tests for the Promoter Finder dataset loader, validator, and graph builder."""

from pathlib import Path

from agents.promoter_finder.datasets import load_datasets, parse_dataset_specs
from agents.promoter_finder.promoter_kg import GraphSettings, build_promoter_graph
from app.config_loader import PROJECT_ROOT, load_yaml_file

CONFIG = load_yaml_file(PROJECT_ROOT / "agents/promoter_finder/config.yaml")
SPECS = parse_dataset_specs(CONFIG["datasets"])
SETTINGS = GraphSettings(
    shared_merchant_min=2,
    household_weight=3.0,
    random_seed=42,
    centrality_weight=0.6,
    quality_weight=0.4,
    promoter_threshold=0.62,
)
CUSTOMERS = "customer_id,segment,product_count,digital_logins_30d\nC1,mass,2,5\nC2,premier,4,20\n"


def _write(folder: Path, files: dict[str, str]) -> Path:
    """Write CSV text files into folder and return it."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_committed_sample_data_loads_without_issues() -> None:
    """The sample data set is valid and every dataset in the registry is present."""
    data = load_datasets(PROJECT_ROOT / CONFIG["storage"]["sample_folder"], SPECS)

    assert data.ok
    assert data.issues == []
    assert set(data.tables) == set(SPECS)
    assert len(data.tables["customers"]) == 48


def test_each_issue_type_is_reported_with_examples(tmp_path: Path) -> None:
    """Duplicates, bad types, missing columns, unknown references, negatives, empty files."""
    folder = _write(
        tmp_path,
        {
            "customers.csv": CUSTOMERS + "C2,mass,1,1\nC3,mass,x,1\n",
            "payme_transfers.csv": "txn_id,sender_id,receiver_id,timestamp\nP1,C1,C2,2026-09-01T10:00:00\n",
            "card_transactions.csv": (
                "txn_id,customer_id,merchant_id,mcc_category,amount,timestamp\n"
                "T1,C1,M1,food,10,2026-09-01T10:00:00\n"
                "T2,C9,M1,food,10,2026-09-01T11:00:00\n"
                "T3,C2,M1,food,-5,2026-09-01T12:00:00\n"
            ),
            "households.csv": "customer_id,household_id\n",
        },
    )

    data = load_datasets(folder, SPECS)
    found = {(issue.dataset, issue.level, tuple(issue.examples)) for issue in data.issues}

    assert found == {
        ("customers", "error", ("row 5: 'x'",)),
        ("customers", "error", ("C2",)),
        ("payme_transfers", "error", ("header: txn_id,sender_id,receiver_id,timestamp",)),
        ("card_transactions", "warning", ("C9",)),
        ("card_transactions", "warning", ("T3",)),
        ("households", "warning", ()),
    }
    assert [row["txn_id"] for row in data.tables["card_transactions"]] == ["T1"]
    assert not data.ok


def test_missing_customers_and_activity_files_block_the_build(tmp_path: Path) -> None:
    """With no customers.csv and no PayMe or card file, both are errors."""
    data = load_datasets(_write(tmp_path, {"survey.csv": "customer_id,nps_score\nC1,9\n"}), SPECS)

    assert {(issue.dataset, issue.level) for issue in data.issues} == {
        ("customers", "error"),
        ("activity", "error"),
    }
    assert not data.ok


def test_unknown_payme_counterparties_become_external_nodes(tmp_path: Path) -> None:
    """A PayMe ID missing from customers.csv is an External node; self transfers are skipped."""
    folder = _write(
        tmp_path,
        {
            "customers.csv": CUSTOMERS,
            "payme_transfers.csv": (
                "txn_id,sender_id,receiver_id,amount,timestamp\n"
                "P1,C1,X9,100,2026-09-01T10:00:00\n"
                "P2,C1,X9,50.5,2026-09-02T10:00:00\n"
                "P3,C2,C1,20,2026-09-03T10:00:00\n"
                "P4,C1,C1,5,2026-09-04T10:00:00\n"
            ),
        },
    )

    built = build_promoter_graph(load_datasets(folder, SPECS), SETTINGS, "uploads")

    assert built.graph.nodes["X9"]["node_type"] == "External"
    assert built.meta["node_counts"] == {"Customer": 2, "External": 1}
    edge = next(iter(built.graph.get_edge_data("C1", "X9").values()))
    assert (edge["edge_type"], edge["weight"], edge["amount"]) == ("PAYME_TRANSFER", 2.0, 150.5)
    assert built.meta["date_ranges"] == {"payme_transfers": {"from": "2026-09-01", "to": "2026-09-04"}}
    assert [w["message"] for w in built.meta["warnings"]] == [
        "1 PayMe transfers had the same sender and receiver; skipped."
    ]


def test_card_spend_creates_merchants_and_shared_merchant_edges(tmp_path: Path) -> None:
    """Two customers at the same two merchants get one SHARED_MERCHANT edge of weight 2."""
    rows = "".join(
        f"T{index},{cid},{merchant},food,10,2026-09-0{index}T10:00:00\n"
        for index, (cid, merchant) in enumerate([("C1", "M1"), ("C1", "M2"), ("C2", "M1"), ("C2", "M2")], start=1)
    )
    folder = _write(
        tmp_path,
        {
            "customers.csv": CUSTOMERS,
            "card_transactions.csv": "txn_id,customer_id,merchant_id,mcc_category,amount,timestamp\n" + rows,
        },
    )

    built = build_promoter_graph(load_datasets(folder, SPECS), SETTINGS, "uploads")

    assert built.meta["edge_counts"] == {"SHARED_MERCHANT": 1, "SPENT_AT": 4}
    shared = next(iter(built.graph.get_edge_data("C1", "C2").values()))
    assert (shared["edge_type"], shared["weight"]) == ("SHARED_MERCHANT", 2.0)
    assert built.scores["C1"]["card_txn_count"] == 2
