"""Tests for the Promoter Finder dataset loader, validator, and graph builder."""

from pathlib import Path

import networkx as nx
import pytest

from agents.promoter_finder.datasets import load_datasets, parse_dataset_specs
from agents.promoter_finder.promoter_kg import GraphSettings, build_promoter_graph, friend_graph
from agents.promoter_finder.promoter_metrics import betweenness
from app.config_loader import PROJECT_ROOT, load_yaml_file

CONFIG = load_yaml_file(PROJECT_ROOT / "agents/promoter_finder/config.yaml")
SPECS = parse_dataset_specs(CONFIG["datasets"])
SETTINGS = GraphSettings(
    shared_merchant_min=2,
    shared_area_min=1,
    district_weight=2.0,
    max_district_members=12,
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
            "customer_locations.csv": "customer_id,district_id\n",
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
        ("customer_locations", "warning", ()),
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


def test_geo_locations_create_district_and_area_edges(tmp_path: Path) -> None:
    """Small districts link residents; shared merchant districts create SHARED_AREA."""
    folder = _write(
        tmp_path,
        {
            "customers.csv": CUSTOMERS + "C3,mass,1,1\n",
            "card_transactions.csv": (
                "txn_id,customer_id,merchant_id,mcc_category,amount,timestamp\n"
                "T1,C1,M1,food,10,2026-09-01T10:00:00\n"
                "T2,C2,M1,food,10,2026-09-01T11:00:00\n"
                "T3,C3,M2,food,10,2026-09-01T12:00:00\n"
            ),
            "customer_locations.csv": (
                "customer_id,district_id\nC1,D1\nC2,D1\nC3,D2\n"
            ),
            "merchant_locations.csv": "merchant_id,district_id\nM1,D1\nM2,D2\n",
        },
    )

    built = build_promoter_graph(load_datasets(folder, SPECS), SETTINGS, "uploads")
    edge_types = built.meta["edge_counts"]

    assert built.scores["C1"]["district_id"] == "D1"
    assert built.graph.nodes["M1"]["district_id"] == "D1"
    assert edge_types["SAME_DISTRICT"] == 1
    assert edge_types["SHARED_AREA"] == 1
    assert next(iter(built.graph.get_edge_data("C1", "C2").values()))["edge_type"] in {
        "SAME_DISTRICT",
        "SHARED_AREA",
        "SHARED_MERCHANT",
    }


def test_large_districts_skip_same_district_edges(tmp_path: Path) -> None:
    """A district above max_district_members does not get all-pairs SAME_DISTRICT edges."""
    customers = "customer_id,segment,product_count,digital_logins_30d\n" + "".join(
        f"C{i},mass,1,1\n" for i in range(1, 5)
    )
    locations = "customer_id,district_id\n" + "".join(f"C{i},BIG\n" for i in range(1, 5))
    folder = _write(
        tmp_path,
        {
            "customers.csv": customers,
            "payme_transfers.csv": (
                "txn_id,sender_id,receiver_id,amount,timestamp\n"
                "P1,C1,C2,10,2026-09-01T10:00:00\n"
            ),
            "customer_locations.csv": locations,
        },
    )
    tight = GraphSettings(
        shared_merchant_min=2,
        shared_area_min=1,
        district_weight=2.0,
        max_district_members=3,
        random_seed=42,
        centrality_weight=0.6,
        quality_weight=0.4,
        promoter_threshold=0.62,
    )

    built = build_promoter_graph(load_datasets(folder, SPECS), tight, "uploads")

    assert "SAME_DISTRICT" not in built.meta["edge_counts"]
    assert any("max_district_members" in w["message"] for w in built.meta["warnings"])


@pytest.mark.parametrize(
    ("direct", "via_c", "path", "c_betweenness"),
    [
        (10.0, 1.0, ["A", "B"], 0.0),  # strong direct tie beats two weak ones
        (1.0, 10.0, ["A", "C", "B"], 1.0),  # two strong ties beat one weak direct tie
    ],
)
def test_paths_treat_strong_ties_as_short(
    direct: float,
    via_c: float,
    path: list[str],
    c_betweenness: float,
) -> None:
    """Path metrics use distance = 1 / weight, not the raw weight or the hop count."""
    graph = nx.MultiDiGraph()
    for node in "ABC":
        graph.add_node(node, node_type="Customer")
    for left, right, weight in [("A", "B", direct), ("A", "C", via_c), ("C", "B", via_c)]:
        graph.add_edge(left, right, edge_type="PAYME_TRANSFER", layer="friend_zone", weight=weight)

    friends = friend_graph(graph)

    assert nx.shortest_path(friends, "A", "B", weight="distance") == path
    assert betweenness(friends)["C"] == c_betweenness


def test_survey_labels_follow_nps_convention(tmp_path: Path) -> None:
    """NPS 9-10 is a promoter, 7-8 passive, 0-6 detractor; unsurveyed stay None."""
    folder = _write(
        tmp_path,
        {
            "customers.csv": CUSTOMERS + "C3,mass,1,1\nC4,mass,1,1\n",
            "payme_transfers.csv": "txn_id,sender_id,receiver_id,amount,timestamp\nP1,C1,C2,5,2026-09-01T10:00:00\n",
            "survey.csv": "customer_id,nps_score\nC1,9\nC2,7\nC3,6\n",
        },
    )

    scores = build_promoter_graph(load_datasets(folder, SPECS), SETTINGS, "uploads").scores

    labels = {cid: (row["nps_score"], row["survey_label"]) for cid, row in scores.items()}
    assert labels == {
        "C1": (9, "promoter"),
        "C2": (7, "passive"),
        "C3": (6, "detractor"),
        "C4": (None, None),
    }
