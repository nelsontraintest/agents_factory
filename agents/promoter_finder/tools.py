"""Tools for the Promoter Finder knowledge-graph agent."""

from pathlib import Path
from typing import Any

from agents.promoter_finder.promoter_kg import PromoterKnowledgeGraph
from agents.promoter_finder.promoter_viz import write_promoter_graph_html
from app.config_loader import PROJECT_ROOT, load_yaml_file

AGENT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = AGENT_DIR / "config.yaml"


def refresh_promoter_graph() -> dict[str, Any]:
    """Rebuild the Credit-Card-first Friend-Zone knowledge graph from demo bank data."""
    engine = _engine()
    stats = engine.refresh()
    payload = engine.export_dict()
    top = engine.find_promoters(1, 0.0)
    focus = top[0]["customer_id"] if top else ""
    ego = engine.export_ego(focus) if focus else payload
    write_promoter_graph_html(
        ego or payload,
        _html_path(),
        focus_customer_id=focus,
        view="ego",
    )
    return {
        "status": "refreshed",
        "stats": stats,
        "default_inspect_url": _inspect_url(focus),
        "card": {
            "title": "Promoter KG refreshed",
            "subtitle": "Rank + communities + ego inspect ready",
            "fields": {
                "Customers": str(stats["customers"]),
                "Promoters": str(stats["promoters"]),
                "Communities": str(stats["communities"]),
                "Bridges": str(stats["bridges"]),
                "Surveyed": str(stats["surveyed"]),
                "Inspect ego": _inspect_url(focus),
            },
        },
    }


def find_promoters(top_n: int = 10, min_quality: float = 0.2) -> dict[str, Any]:
    """Rank likely Promoters using centrality × customer quality on the Friend-Zone graph."""
    config = _load_config()
    hard_max = int(config["scoring"]["hard_max_top_n"])
    limit = max(1, min(int(top_n), hard_max))
    quality = max(0.0, min(float(min_quality), 1.0))
    engine = _engine()
    engine.load_or_refresh()
    promoters = engine.find_promoters(limit, quality)
    leader = promoters[0]["customer_id"] if promoters else ""
    cards = [
        {
            "title": row["name"],
            "subtitle": f"{row['customer_id']} · score {row['promoter_score']}",
            "fields": {
                "Promoter": "Yes" if row["is_promoter"] else "Candidate",
                "Community": str(row.get("community_id")),
                "Bridge": "Yes" if row.get("is_bridge") else "No",
                "Centrality": str(row["centrality_score"]),
                "Quality": str(row["quality_score"]),
                "Survey": str(row.get("survey_label") or "not surveyed"),
            },
        }
        for row in promoters[:5]
    ]
    return {
        "status": "ok",
        "top_n": limit,
        "min_quality": quality,
        "count": len(promoters),
        "promoters": promoters,
        "cards": cards,
        "card": {
            "title": "Likely Promoters",
            "subtitle": f"Top {len(promoters)} · use ego inspect, not full graph",
            "fields": {
                "Leader": promoters[0]["name"] if promoters else "None",
                "Leader score": str(promoters[0]["promoter_score"]) if promoters else "-",
                "Inspect ego": _inspect_url(leader) if leader else "-",
            },
        },
    }


def explain_customer_promoter_score(customer_id: str) -> dict[str, Any]:
    """Explain one customer's promoter score using centrality, quality, community, and links."""
    clean_id = customer_id.strip()
    if not clean_id:
        return {"error": "Please provide a customer_id like C0007."}
    engine = _engine()
    engine.load_or_refresh()
    detail = engine.explain_customer(clean_id)
    if detail is None:
        return {"error": f"Customer '{clean_id}' was not found in the graph."}
    customer = detail["customer"]
    community = detail.get("community") or {}
    return {
        "status": "ok",
        "detail": detail,
        "card": {
            "title": customer["name"],
            "subtitle": f"{customer['customer_id']} · promoter={customer['is_promoter']}",
            "fields": {
                "Promoter score": str(customer["promoter_score"]),
                "Centrality": str(customer["centrality_score"]),
                "Quality": str(customer["quality_score"]),
                "Community": str(customer.get("community_id")),
                "Community size": str(community.get("size", "-")),
                "Bridge": "Yes" if customer.get("is_bridge") else "No",
                "Survey": str(customer.get("survey_label") or "not surveyed"),
                "Inspect ego": _inspect_url(clean_id),
            },
        },
    }


def list_friend_zone_communities() -> dict[str, Any]:
    """List Friend-Zone communities with size and promoter counts."""
    engine = _engine()
    engine.load_or_refresh()
    communities = engine.list_communities()
    return {
        "status": "ok",
        "count": len(communities),
        "communities": communities,
        "card": {
            "title": "Friend-Zone communities",
            "subtitle": f"{len(communities)} communities detected",
            "fields": {
                "Largest promoters": (
                    f"{communities[0]['community_id']} ({communities[0]['promoter_count']})"
                    if communities
                    else "-"
                ),
                "Top member": (
                    communities[0]["top_members"][0]["customer_id"]
                    if communities and communities[0]["top_members"]
                    else "-"
                ),
            },
        },
    }


def find_bridge_customers(top_n: int = 8) -> dict[str, Any]:
    """Find bridge customers who connect multiple Friend-Zone communities."""
    config = _load_config()
    hard_max = int(config["scoring"]["hard_max_top_n"])
    limit = max(1, min(int(top_n), hard_max))
    engine = _engine()
    engine.load_or_refresh()
    bridges = engine.find_bridges(limit)
    return {
        "status": "ok",
        "count": len(bridges),
        "bridges": bridges,
        "card": {
            "title": "Bridge customers",
            "subtitle": "High betweenness / multi-community connectors",
            "fields": {
                "Top bridge": bridges[0]["name"] if bridges else "None",
                "Bridge score": str(bridges[0]["bridge_score"]) if bridges else "-",
                "Community": str(bridges[0].get("community_id")) if bridges else "-",
                "Inspect ego": _inspect_url(bridges[0]["customer_id"]) if bridges else "-",
            },
        },
    }


def validate_promoters_against_survey() -> dict[str, Any]:
    """Compare graph-inferred Promoters with the surveyed NPS subset (demo labels)."""
    engine = _engine()
    engine.load_or_refresh()
    report = engine.survey_overlap_report()
    return {
        "status": "ok",
        "report": report,
        "card": {
            "title": "Survey overlap validation",
            "subtitle": "Graph Promoter vs surveyed Promoter",
            "fields": {
                "Surveyed": str(report.get("surveyed_count")),
                "Precision": str(report.get("precision")),
                "Recall": str(report.get("recall")),
                "F1": str(report.get("f1")),
                "TP/FP/FN": (
                    f"{report.get('true_positives')}/"
                    f"{report.get('false_positives')}/"
                    f"{report.get('false_negatives')}"
                ),
            },
        },
    }


def inspect_promoter_graph(focus_customer_id: str = "", view: str = "ego") -> dict[str, Any]:
    """Open an inspectable graph page. Default is ego-network; pass view='full' only if needed."""
    engine = _engine()
    engine.load_or_refresh()
    focus = focus_customer_id.strip()
    mode = view.strip().lower() if view.strip() else "ego"
    if mode not in {"ego", "full"}:
        return {"error": "view must be 'ego' or 'full'."}

    if not focus:
        top = engine.find_promoters(1, 0.0)
        focus = top[0]["customer_id"] if top else ""

    if mode == "ego":
        if not focus:
            return {"error": "No customer available to build an ego-network."}
        payload = engine.export_ego(focus)
        if payload is None:
            return {"error": f"focus_customer_id '{focus}' was not found."}
    else:
        payload = engine.export_dict()
        if focus and focus not in {node["id"] for node in payload["nodes"]}:
            return {"error": f"focus_customer_id '{focus}' was not found."}

    html_name = (
        str(_load_config()["storage"]["ego_html_name"])
        if mode == "ego"
        else str(_load_config()["storage"]["graph_html_name"])
    )
    html_path = _output_folder() / html_name
    write_promoter_graph_html(payload, html_path, focus_customer_id=focus, view=mode)
    url = _url_for(html_name, focus if mode == "ego" else focus)
    return {
        "status": "ok",
        "view": mode,
        "focus_customer_id": focus or None,
        "html_path": str(html_path),
        "inspect_url": url,
        "stats": payload.get("stats", {}),
        "card": {
            "title": "Open graph inspector",
            "subtitle": f"{mode} view · {focus or 'full network'}",
            "fields": {
                "Inspect URL": url,
                "Nodes shown": str(payload.get("stats", {}).get("node_count")),
                "Hint": "Prefer ego view for analysis; full view is advanced only.",
            },
        },
    }


def describe_graph_schema() -> dict[str, Any]:
    """Describe Knowledge Graph node/edge types, including Credit Card spend links."""
    engine = _engine()
    schema = engine.schema()
    return {
        "status": "ok",
        "schema": schema,
        "card": {
            "title": "Promoter KG schema",
            "subtitle": "Credit Card first, Friend Zone projection",
            "fields": {
                "Nodes": ", ".join(schema["nodes"]),
                "CC edge": "SPENT_AT",
                "Friend-Zone edges": "SHARED_MERCHANT, SAME_HOUSEHOLD, P2P_TRANSFER",
                "Inspection": str(schema.get("inspection_standard")),
            },
        },
    }


def _load_config() -> dict[str, Any]:
    """Read agents/promoter_finder/config.yaml."""
    return load_yaml_file(CONFIG_FILE)


def _engine() -> PromoterKnowledgeGraph:
    """Create a PromoterKnowledgeGraph using YAML settings."""
    config = _load_config()
    return PromoterKnowledgeGraph(
        output_folder=PROJECT_ROOT / config["storage"]["output_folder"],
        customer_count=int(config["graph"]["customer_count"]),
        merchant_count=int(config["graph"]["merchant_count"]),
        random_seed=int(config["graph"]["random_seed"]),
        shared_merchant_min=int(config["graph"]["shared_merchant_min"]),
        centrality_weight=float(config["scoring"]["centrality_weight"]),
        quality_weight=float(config["scoring"]["quality_weight"]),
        promoter_threshold=float(config["scoring"]["promoter_threshold"]),
    )


def _output_folder() -> Path:
    """Return the promoter graph output folder."""
    config = _load_config()
    folder = PROJECT_ROOT / config["storage"]["output_folder"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _html_path() -> Path:
    """Return the default ego inspector HTML path from config."""
    config = _load_config()
    return _output_folder() / config["storage"]["ego_html_name"]


def _inspect_url(focus_customer_id: str = "") -> str:
    """Build the Playground URL for the default ego inspector page."""
    config = _load_config()
    return _url_for(str(config["storage"]["ego_html_name"]), focus_customer_id)


def _url_for(html_name: str, focus_customer_id: str = "") -> str:
    """Build an /artifacts/promoter_finder URL for a generated HTML file."""
    config = _load_config()
    base = str(config["server"]["public_base_url"]).rstrip("/")
    url = f"{base}/artifacts/promoter_finder/{html_name}"
    if focus_customer_id.strip():
        url += f"?focus={focus_customer_id.strip()}"
    return url


TOOLS = [
    refresh_promoter_graph,
    find_promoters,
    explain_customer_promoter_score,
    list_friend_zone_communities,
    find_bridge_customers,
    validate_promoters_against_survey,
    inspect_promoter_graph,
    describe_graph_schema,
]
