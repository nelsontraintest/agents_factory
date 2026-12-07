"""Unit tests for Promoter Knowledge Graph analytics upgrades."""

from pathlib import Path

import agents.promoter_finder.tools as promoter_tools
from agents.promoter_finder.promoter_kg import PromoterKnowledgeGraph
from agents.promoter_finder.promoter_viz import write_promoter_graph_html


def _engine(tmp_path: Path) -> PromoterKnowledgeGraph:
    """Create a small deterministic promoter graph engine for tests."""
    return PromoterKnowledgeGraph(
        output_folder=tmp_path / "promoter_kg",
        customer_count=20,
        merchant_count=12,
        random_seed=7,
        shared_merchant_min=2,
        centrality_weight=0.6,
        quality_weight=0.4,
        promoter_threshold=0.55,
    )


def test_refresh_builds_communities_bridges_and_survey(tmp_path: Path) -> None:
    """Refreshing creates CC edges plus communities, bridges, and survey labels."""
    engine = _engine(tmp_path)
    stats = engine.refresh()
    assert stats["cc_spend_edges"] > 0
    assert stats["friend_zone_edges"] > 0
    assert stats["promoters"] >= 1
    assert stats["communities"] >= 1
    assert stats["surveyed"] >= 1
    communities = engine.list_communities()
    assert communities[0]["community_id"].startswith("COMM-")
    bridges = engine.find_bridges(5)
    assert len(bridges) >= 1
    report = engine.survey_overlap_report()
    assert report["surveyed_count"] >= 1
    assert "precision" in report


def test_export_ego_is_much_smaller_than_full_graph(tmp_path: Path) -> None:
    """Ego export keeps a local neighborhood instead of the full hairball."""
    engine = _engine(tmp_path)
    engine.refresh()
    full = engine.export_dict()
    leader = engine.find_promoters(1, 0.0)[0]["customer_id"]
    ego = engine.export_ego(leader)
    assert ego is not None
    assert ego["stats"]["node_count"] < full["stats"]["node_count"]
    assert ego["focus_customer_id"] == leader
    assert any(node["id"] == leader for node in ego["nodes"])


def test_tools_refresh_find_and_inspect_ego(tmp_path: Path, monkeypatch) -> None:
    """Tool wrappers refresh analytics and write an ego inspector HTML page."""
    out = tmp_path / "promoter_kg"
    config = {
        "graph": {
            "customer_count": 16,
            "merchant_count": 10,
            "random_seed": 3,
            "shared_merchant_min": 2,
        },
        "scoring": {
            "centrality_weight": 0.6,
            "quality_weight": 0.4,
            "promoter_threshold": 0.5,
            "default_top_n": 5,
            "hard_max_top_n": 10,
        },
        "storage": {
            "output_folder": str(out),
            "graph_json_name": "friend_zone_graph.json",
            "graph_html_name": "friend_zone_graph.html",
            "ego_html_name": "friend_zone_ego.html",
        },
        "server": {"public_base_url": "http://127.0.0.1:8000"},
    }
    monkeypatch.setattr(promoter_tools, "_load_config", lambda: config)
    monkeypatch.setattr(
        promoter_tools,
        "_engine",
        lambda: PromoterKnowledgeGraph(
            output_folder=out,
            customer_count=16,
            merchant_count=10,
            random_seed=3,
            shared_merchant_min=2,
            centrality_weight=0.6,
            quality_weight=0.4,
            promoter_threshold=0.5,
        ),
    )
    monkeypatch.setattr(promoter_tools, "_html_path", lambda: out / "friend_zone_ego.html")
    monkeypatch.setattr(promoter_tools, "_output_folder", lambda: out)

    refreshed = promoter_tools.refresh_promoter_graph()
    assert refreshed["status"] == "refreshed"
    assert (out / "friend_zone_ego.html").exists()

    found = promoter_tools.find_promoters(top_n=3, min_quality=0.0)
    assert found["count"] >= 1
    leader = found["promoters"][0]["customer_id"]
    explained = promoter_tools.explain_customer_promoter_score(leader)
    assert explained["status"] == "ok"
    communities = promoter_tools.list_friend_zone_communities()
    assert communities["count"] >= 1
    bridges = promoter_tools.find_bridge_customers(top_n=3)
    assert bridges["count"] >= 1
    survey = promoter_tools.validate_promoters_against_survey()
    assert survey["report"]["surveyed_count"] >= 1

    inspected = promoter_tools.inspect_promoter_graph(leader, view="ego")
    assert inspected["view"] == "ego"
    html = Path(inspected["html_path"]).read_text(encoding="utf-8")
    assert "EGO VIEW" in html

    payload = promoter_tools._engine().export_ego(leader)
    assert payload is not None
    write_promoter_graph_html(payload, out / "focus.html", focus_customer_id=leader, view="ego")
