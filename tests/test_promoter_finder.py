"""Tests for the Promoter Finder tools on the committed sample data and on uploads."""

import copy
import csv
from pathlib import Path

import pytest

import agents.promoter_finder.tools as promoter_tools
from agents.promoter_finder.promoter_metrics import survey_overlap
from app.artifact_store import ArtifactStore
from app.config_loader import load_yaml_file
from app.models import ToolContext
from app.upload_store import UploadStore

REAL_CONFIG = load_yaml_file(promoter_tools.CONFIG_FILE)


@pytest.fixture
def context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    """A tool context over temp artifacts and uploads, with graph.json kept in tmp."""
    config = copy.deepcopy(REAL_CONFIG)
    config["storage"]["output_folder"] = str(tmp_path / "promoter_finder")
    config["storage"]["shortlist_db"] = str(tmp_path / "promoter_finder.db")
    monkeypatch.setattr(promoter_tools, "_load_config", lambda: config)
    return ToolContext(
        agent_id="promoter_finder",
        session_id="sess-1",
        state={},
        artifacts=ArtifactStore(tmp_path / "artifacts", "/artifacts"),
        uploads=UploadStore(tmp_path / "uploads", 1_000_000, [".csv"]),
    )


def _artifact(context: ToolContext, url: str) -> str:
    """Read a saved artifact's text from its URL."""
    name = url.rsplit("/", 1)[-1]
    return (context.artifacts.root_folder / "promoter_finder" / "sess-1" / name).read_text()


def test_build_graph_from_sample_reports_counts_and_saves_graph(context: ToolContext, tmp_path: Path) -> None:
    """Building from the sample data reports node counts and writes graph.json."""
    result = promoter_tools.build_graph(context, source="sample")

    assert result["status"] == "built"
    assert result["source"] == "sample"
    assert result["node_counts"] == {"Customer": 48, "External": 10, "Merchant": 25}
    assert result["date_ranges"]["payme_transfers"] == {"from": "2026-08-31", "to": "2026-11-27"}
    assert (tmp_path / "promoter_finder" / "graph.json").exists()


def test_auto_source_prefers_uploads_and_reports_their_issues(context: ToolContext, tmp_path: Path) -> None:
    """An uploaded customers.csv makes auto use uploads; bad files build nothing."""
    context.uploads.save("promoter_finder", "customers.csv", b"customer_id,segment\nC1,mass\n")

    result = promoter_tools.build_graph(context)

    assert (result["status"], result["source"]) == ("invalid", "uploads")
    assert {issue["dataset"] for issue in result["issues"]} == {"customers", "activity"}
    assert not (tmp_path / "promoter_finder" / "graph.json").exists()


def test_build_graph_from_valid_uploads(context: ToolContext) -> None:
    """Valid uploaded files build a graph from the uploads folder."""
    context.uploads.save(
        "promoter_finder",
        "customers.csv",
        b"customer_id,segment,product_count,digital_logins_30d\nC1,mass,2,5\nC2,premier,4,20\n",
    )
    context.uploads.save(
        "promoter_finder",
        "payme_transfers.csv",
        b"txn_id,sender_id,receiver_id,amount,timestamp\nP1,C1,C2,80,2026-09-01T10:00:00\n",
    )

    result = promoter_tools.build_graph(context, source="auto")

    assert (result["status"], result["source"]) == ("built", "uploads")
    assert result["node_counts"] == {"Customer": 2}
    assert result["edge_counts"] == {"PAYME_TRANSFER": 1}
    assert promoter_tools.validate_promoters_against_survey(context)["status"] == "no_survey"


def test_survey_validation_on_sample_data(context: ToolContext) -> None:
    """The sample survey.csv answers are compared with the graph labels."""
    report = promoter_tools.validate_promoters_against_survey(context)["report"]

    assert report["surveyed_count"] == 14
    assert report["true_positives"] + report["false_negatives"] == report["survey_promoters"]


def test_survey_overlap_counts_hits_and_misses() -> None:
    """One hit, one false alarm, one miss, one correct reject: precision = recall = 0.5."""
    rows = [
        ("A", True, 10, "promoter"),
        ("B", True, 7, "passive"),
        ("C", False, 9, "promoter"),
        ("D", False, 2, "detractor"),
        ("E", True, None, None),
    ]
    scores = {
        cid: {"is_promoter": graph_promoter, "nps_score": nps, "survey_label": label}
        for cid, graph_promoter, nps, label in rows
    }

    report = survey_overlap(scores)

    assert report == {
        "surveyed_count": 4,
        "survey_promoters": 2,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 1,
    }


def test_describe_input_format_saves_a_template_per_dataset(context: ToolContext) -> None:
    """Every dataset is described, and its template has the header plus two rows."""
    result = promoter_tools.describe_input_format(context)

    names = [item["file_name"] for item in result["datasets"]]
    assert names == [
        "customers.csv",
        "payme_transfers.csv",
        "card_transactions.csv",
        "customer_locations.csv",
        "merchant_locations.csv",
        "survey.csv",
    ]
    payme = result["datasets"][1]
    rows = list(csv.reader(_artifact(context, payme["template_url"]).splitlines()))
    assert rows[0] == ["txn_id", "sender_id", "receiver_id", "amount", "timestamp"]
    assert len(rows) == 3
    assert promoter_tools.describe_input_format(context, "nope")["error"].startswith("Unknown dataset")


def test_analysis_tools_build_the_graph_on_first_use(context: ToolContext) -> None:
    """Without graph.json, tools build from sample data; inspect saves an HTML artifact."""
    found = promoter_tools.find_promoters(context, top_n=3, min_quality=0.0)
    leader = found["promoters"][0]["customer_id"]
    explained = promoter_tools.explain_customer_promoter_score(context, leader)
    inspected = promoter_tools.inspect_promoter_graph(context, leader, view="ego")

    assert [row["customer_id"] for row in found["promoters"]] == ["C0033", "C0009", "C0025"]
    assert explained["detail"]["customer"]["promoter_score"] == found["promoters"][0]["promoter_score"]
    assert explained["detail"]["reach"]["1_hop"]["customers"] > 0
    assert "C0033" in _artifact(context, inspected["view_url"])
    assert promoter_tools.explain_customer_promoter_score(context, "C9999")["error"]


def test_compare_centralities_ranks_and_saves_an_agreement_view(context: ToolContext) -> None:
    """Rows come sorted by agreement, with a rank per measure and a saved HTML view."""
    result = promoter_tools.compare_centralities(context, top_n=5)

    counts = [row["times_in_top_n"] for row in result["customers"]]
    assert len(counts) == 5 and counts == sorted(counts, reverse=True)
    assert set(result["metric_notes"]) == set(promoter_tools.CENTRALITIES)
    assert "times_in_top_n" in _artifact(context, result["view_url"])


def test_detect_communities_finds_the_low_engagement_circle_untapped(context: ToolContext) -> None:
    """The sample's six circles are found, and the C0041-C0048 circle has no promoter."""
    result = promoter_tools.detect_communities(context, method="louvain")

    untapped = [row for row in result["communities"] if row["community_id"] in result["untapped_circles"]]
    assert result["community_count"] == 6
    assert len(untapped) == 1
    assert set(untapped[0]["top_members"]) <= {f"C00{index}" for index in range(41, 49)}
    assert "community" in _artifact(context, result["view_url"])
    assert promoter_tools.detect_communities(context, method="magic")["error"]


def test_bill_split_hosts_are_the_circle_hosts_and_respect_the_window(context: ToolContext) -> None:
    """The five designed dinner hosts lead; C0014's 10-12 h repayments count only at 12 h."""
    six = promoter_tools.find_bill_split_hosts(context, window_hours=6)
    twelve = promoter_tools.find_bill_split_hosts(context, window_hours=12, top_n=25)

    assert {host["customer_id"] for host in six["hosts"][:5]} == {"C0001", "C0009", "C0017", "C0025", "C0033"}
    assert "C0014" not in {host["customer_id"] for host in six["hosts"]}
    assert "C0014" in {host["customer_id"] for host in twelve["hosts"]}


def test_predict_relationships_for_one_customer(context: ToolContext) -> None:
    """Every suggested pair starts with the chosen customer and is not linked yet."""
    result = promoter_tools.predict_relationships(context, customer_id="C0041", top_n=5)

    assert len(result["pairs"]) == 5
    assert all(pair["pair"][0] == "C0041" for pair in result["pairs"])
    assert promoter_tools.predict_relationships(context, customer_id="C9999")["error"]


def test_build_tree_backbone_and_referral_views(context: ToolContext) -> None:
    """The backbone spans the people graph; referral reach is split by hop."""
    backbone = promoter_tools.build_tree(context, kind="backbone")
    referral = promoter_tools.build_tree(context, kind="referral", customer_id="C0033", hops=9)

    assert backbone["tree_edges"] == 58 - backbone["components"]  # 48 customers + 10 External
    assert referral["hops"] == 3
    assert [row["hop"] for row in referral["reach_by_hop"]] == [1, 2, 3]
    assert "C0033" not in referral["non_promoter_customers_in_reach"]
    assert "REFERRAL" in _artifact(context, referral["view_url"])
    assert promoter_tools.build_tree(context, kind="referral")["error"]


def test_shortlist_save_replace_and_list_round_trip(context: ToolContext) -> None:
    """A name saved twice keeps only the second list; the CSV holds score and community."""
    first = promoter_tools.save_shortlist(context, "dinner hosts", ["C0033", "C0025"], "Host dinners")
    second = promoter_tools.save_shortlist(context, "dinner hosts", ["C0001", " C0001 "], "Referral pilot")
    promoter_tools.save_shortlist(context, "untapped", ["C0041"], "Circle with no promoter")

    listed = {item["name"]: item for item in promoter_tools.list_shortlists()["shortlists"]}

    assert (first["count"], second["count"]) == (2, 1)
    assert listed["dinner hosts"]["customer_ids"] == ["C0001"]
    assert listed["dinner hosts"]["reason"] == "Referral pilot"
    assert listed["untapped"]["count"] == 1
    assert _artifact(context, second["csv_url"]) == (
        "id,promoter_score,community,reason\nC0001,0.8645,COMM-01,Referral pilot\n"
    )


def test_shortlist_with_an_unknown_id_saves_nothing(context: ToolContext) -> None:
    """An ID that is not a customer in the graph rejects the whole shortlist."""
    result = promoter_tools.save_shortlist(context, "typo", ["C0033", "C9999"], "x")

    assert "C9999" in result["error"]
    assert promoter_tools.list_shortlists()["count"] == 0


def test_compare_layers_combined_matches_the_promoter_ranking(context: ToolContext) -> None:
    """The combined layer reproduces find_promoters; overlaps cover every layer pair."""
    layers = promoter_tools.compare_layers(context, top_n=5)
    promoters = promoter_tools.find_promoters(context, top_n=5, min_quality=0.0)["promoters"]

    assert layers["top"]["combined"] == [row["customer_id"] for row in promoters]
    assert set(layers["top"]) == {"card", "payme", "geo", "combined"}
    assert all(len(ids) == 5 for ids in layers["top"].values())
    # Two lists of 5 sharing k customers have 10 - k customers in either list.
    for pair, shared in layers["shared_in_top_n"].items():
        assert layers["jaccard_overlap"][pair] == round(shared / (10 - shared), 4)
