"""Tools for the Promoter Finder knowledge-graph agent."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from agents.promoter_finder.datasets import (
    DatasetSpec,
    LoadedDatasets,
    load_datasets,
    parse_dataset_specs,
)
from agents.promoter_finder.promoter_kg import (
    GraphSettings,
    PromoterGraph,
    build_promoter_graph,
    friend_digraph,
    friend_graph,
)
from agents.promoter_finder.promoter_metrics import (
    CENTRALITIES,
    COMMUNITY_METHODS,
    community_labels,
    find_bridges,
    find_communities,
    modularity,
    rank_centralities,
    summarize_communities,
    survey_overlap,
    weighted_pagerank,
)
from agents.promoter_finder.promoter_viz import render_graph_html
from app.config_loader import PROJECT_ROOT, load_yaml_file
from app.models import ToolContext

AGENT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = AGENT_DIR / "config.yaml"
SOURCES = ("auto", "uploads", "sample")
UPLOAD_HINT = (
    "Upload these CSV files with the Upload button next to the chat box. They are kept "
    "for this agent across chats. Then ask me to build the graph."
)


def describe_input_format(tool_context: ToolContext, dataset: str = "") -> dict[str, Any]:
    """Explain which CSV files the analyst should upload and in what format.

    Call it first when the user has no data yet or asks what to provide. Returns each
    file's columns (type, required, example), what it adds to the graph, and a template
    CSV URL. dataset: one name such as payme_transfers, or empty for all files.
    """
    config = _load_config()
    specs = parse_dataset_specs(config["datasets"])
    if dataset.strip() and dataset.strip() not in specs:
        return {"error": f"Unknown dataset '{dataset}'. Choose from: {', '.join(specs)}."}
    chosen = [specs[dataset.strip()]] if dataset.strip() else list(specs.values())
    sample_folder = PROJECT_ROOT / config["storage"]["sample_folder"]
    described = [_describe_dataset(spec, sample_folder, tool_context) for spec in chosen]
    return {
        "status": "ok",
        "upload_hint": UPLOAD_HINT,
        "datasets": [summary for summary, _ in described],
        "cards": [card for _, card in described],
    }


def build_graph(tool_context: ToolContext, source: str = "auto") -> dict[str, Any]:
    """Validate the data files and build the Friend-Zone graph, then score Promoters.

    source: auto (the uploaded files if customers.csv was uploaded, else the sample
    data), uploads, or sample. If the files have errors it returns the issues and builds
    nothing. Returns counts per node type, edge type, and layer, date ranges, warnings.
    """
    choice = source.strip().lower() or "auto"
    if choice not in SOURCES:
        return {"error": f"source must be one of: {', '.join(SOURCES)}."}
    config = _load_config()
    source_name, data = _load_source(choice, tool_context, config)
    if not data.ok:
        return _invalid_data_result(source_name, data)
    meta = _build_and_save(source_name, data, config).meta
    counts = [["Nodes", name, count] for name, count in meta["node_counts"].items()]
    counts += [["Edges", name, count] for name, count in meta["edge_counts"].items()]
    counts += [["Layer", name, count] for name, count in meta["layer_counts"].items()]
    keys = ("node_counts", "edge_counts", "layer_counts", "date_ranges", "promoter_count")
    return {
        "status": "built",
        "source": source_name,
        **{key: meta[key] for key in keys},
        "warnings": [warning["message"] for warning in meta["warnings"]],
        "card": {
            "title": "Friend-Zone graph built",
            "subtitle": f"From {source_name} data · {meta['promoter_count']} promoters",
            "fields": {name: f"{span['from']} to {span['to']}" for name, span in meta["date_ranges"].items()},
            "table": {"columns": ["Part", "Type", "Count"], "rows": counts},
        },
    }


def find_promoters(
    tool_context: ToolContext,
    top_n: int = 10,
    min_quality: float = 0.2,
) -> dict[str, Any]:
    """Rank likely Promoters by promoter score (Friend-Zone PageRank and customer quality)."""
    limit = _clamp_top_n(top_n)
    quality = max(0.0, min(float(min_quality), 1.0))
    ranked = [row for row in _load_graph(tool_context).ranked() if row["quality_score"] >= quality]
    rows = ([row for row in ranked if row["is_promoter"]] or ranked)[:limit]
    return {
        "status": "ok",
        "count": len(rows),
        "promoters": [_brief(row) for row in rows],
        "card": {
            "title": "Likely Promoters",
            "subtitle": f"Top {len(rows)} by promoter score · min quality {quality}",
            "table": _score_table(rows),
        },
    }


def explain_customer_promoter_score(tool_context: ToolContext, customer_id: str) -> dict[str, Any]:
    """Explain one customer's promoter score: centrality, quality, ties, community, reach."""
    clean_id = customer_id.strip()
    if not clean_id:
        return {"error": "Please provide a customer_id like C0007."}
    detail = _load_graph(tool_context).explain(clean_id)
    if detail is None:
        return {"error": f"Customer '{clean_id}' is not in the graph."}
    row, community, reach = detail["customer"], detail["community"], detail["reach"]
    links = [
        [link["neighbor_id"], link["neighbor_type"], ", ".join(link["edge_types"]), link["weight"]]
        for link in detail["top_friend_zone_links"]
    ]
    return {
        "status": "ok",
        "detail": detail,
        "card": {
            "title": clean_id,
            "subtitle": f"Promoter score {row['promoter_score']} · {'Promoter' if row['is_promoter'] else 'not a Promoter'}",
            "fields": {
                "Centrality (0-1)": row["centrality_score"],
                "Quality (0-1)": row["quality_score"],
                "Community": f"{community['community_id']} · {community['promoters']} promoters of {community['customers']}",
                "Reach, 1 hop": f"{reach['1_hop']['customers']} customers, {reach['1_hop']['external']} external",
                "Reach, 2 hops": f"{reach['2_hop']['customers']} customers, {reach['2_hop']['external']} external",
            },
            "table": {"columns": ["Linked to", "Type", "Via", "Strength"], "rows": links},
        },
    }


def compare_centralities(tool_context: ToolContext, top_n: int = 10) -> dict[str, Any]:
    """Compare seven centrality measures on the Friend-Zone graph and show where they agree.

    Ranks customers by degree, strength, PageRank, eigenvector, betweenness, closeness,
    and k-core, counts how often each customer is in the top N, and saves a graph view
    coloured by that count. Use it to find customers who are central by every measure.
    """
    limit = _clamp_top_n(top_n)
    graph = _load_graph(tool_context)
    friends = friend_graph(graph.graph)
    pagerank = weighted_pagerank(friend_digraph(graph.graph))
    rows = rank_centralities(friends, pagerank, sorted(graph.scores), limit)
    agreement = {row["customer_id"]: row["times_in_top_n"] for row in rows}
    columns = ["Customer", *CENTRALITIES, f"Times in top {limit}"]
    table = {"columns": columns, "rows": [[row[key] for key in ("customer_id", *CENTRALITIES, "times_in_top_n")] for row in rows[:limit]]}
    url = _save_view(
        tool_context, graph, set(friends), "centralities.html", "Centrality agreement",
        table, color_by="times_in_top_n", values=agreement,
    )
    return {
        "status": "ok",
        "top_n": limit,
        "customers": rows[:limit],
        "metric_notes": _load_config()["metric_notes"],
        "view_url": url,
        "card": {
            "title": "Centrality agreement",
            "subtitle": f"Rank per measure (1 = highest) · agreement = times in the top {limit}",
            "fields": {"Open view": url},
            "table": table,
        },
    }


def detect_communities(tool_context: ToolContext, method: str = "louvain") -> dict[str, Any]:
    """Find friend circles (communities), their promoters, untapped circles, and bridges.

    method: louvain (default), greedy_modularity, or label_propagation. Returns the
    modularity, each community's size and promoter density, untapped circles (no
    promoter yet), bridge customers who link circles, and a view coloured by community.
    """
    choice = method.strip().lower() or "louvain"
    if choice not in COMMUNITY_METHODS:
        return {"error": f"method must be one of: {', '.join(COMMUNITY_METHODS)}."}
    limits = _load_config()["communities"]
    graph = _load_graph(tool_context)
    friends = friend_graph(graph.graph)
    communities = find_communities(friends, choice, _seed())
    community_of = community_labels(communities)
    rows = summarize_communities(communities, graph.scores)
    listed = [row for row in rows if row["customers"] >= limits["min_customers"]]
    result = {
        "status": "ok",
        "method": choice,
        "modularity": modularity(friends, communities),
        "community_count": len(listed),
        "small_groups": len(rows) - len(listed),
        "communities": listed,
        "untapped_circles": [row["community_id"] for row in listed if row["promoters"] == 0],
        "bridges": find_bridges(friends, community_of, set(graph.scores), limits["bridge_count"]),
    }
    card = _communities_card(result)
    result["view_url"] = _save_view(
        tool_context, graph, set(friends), f"communities_{choice}.html", card["title"],
        card["table"], color_by="community", values=community_of,
    )
    card["fields"]["Open view"] = result["view_url"]
    return {**result, "card": card}


def validate_promoters_against_survey(tool_context: ToolContext) -> dict[str, Any]:
    """Check graph Promoters against survey.csv NPS Promoters (9-10): precision, recall."""
    graph = _load_graph(tool_context)
    if "survey" not in graph.meta["row_counts"]:
        note = (
            f"The {graph.meta['source']} data has no survey.csv, so there are no NPS answers "
            "to validate against. Upload survey.csv (customer_id, nps_score) and rebuild."
        )
        return {"status": "no_survey", "note": note}
    report = survey_overlap(graph.scores)
    return {
        "status": "ok",
        "report": report,
        "card": {
            "title": "Survey overlap validation",
            "subtitle": "Graph Promoter vs NPS Promoter (9-10)",
            "fields": {key.replace("_", " ").capitalize(): value for key, value in report.items()},
        },
    }


def inspect_promoter_graph(
    tool_context: ToolContext,
    focus_customer_id: str = "",
    view: str = "ego",
) -> dict[str, Any]:
    """Open an interactive graph page. Default is the ego view; view='full' only if asked."""
    mode = view.strip().lower() or "ego"
    if mode not in ("ego", "full"):
        return {"error": "view must be 'ego' or 'full'."}
    graph = _load_graph(tool_context)
    focus = focus_customer_id.strip() or graph.ranked()[0]["customer_id"]
    if focus not in graph.scores:
        return {"error": f"focus_customer_id '{focus}' is not in the graph."}
    node_ids = graph.ego_node_ids(focus) if mode == "ego" else set(graph.graph.nodes)
    shown = [row for row in graph.ranked() if row["customer_id"] in node_ids][:10]
    url = _save_view(
        tool_context, graph, node_ids, f"inspect_{mode}_{focus}.html",
        f"Promoter graph · {mode} view", _score_table(shown), focus_id=focus,
    )
    return {
        "status": "ok",
        "view": mode,
        "focus_customer_id": focus,
        "view_url": url,
        "node_count": len(node_ids),
        "card": {
            "title": "Graph inspector",
            "subtitle": f"{mode} view · focus {focus}",
            "fields": {"Open view": url, "Nodes shown": len(node_ids)},
        },
    }


def _load_config() -> dict[str, Any]:
    """Read agents/promoter_finder/config.yaml."""
    return load_yaml_file(CONFIG_FILE)


def _seed() -> int:
    """Return the seed that makes community detection repeatable."""
    return int(_load_config()["graph"]["random_seed"])


def _clamp_top_n(top_n: int) -> int:
    """Keep top_n between 1 and the configured hard maximum."""
    return max(1, min(int(top_n), int(_load_config()["scoring"]["hard_max_top_n"])))


def _graph_file(config: dict[str, Any]) -> Path:
    """Return where the built graph is stored (data storage, not served)."""
    return PROJECT_ROOT / config["storage"]["output_folder"] / config["storage"]["graph_json_name"]


def _load_source(
    choice: str,
    tool_context: ToolContext,
    config: dict[str, Any],
) -> tuple[str, LoadedDatasets]:
    """Pick uploads or sample data (auto prefers an uploaded customers.csv) and load it."""
    specs = parse_dataset_specs(config["datasets"])
    uploads = tool_context.uploads_folder
    if choice == "auto":
        choice = "uploads" if (uploads / specs["customers"].file_name).exists() else "sample"
    folder = uploads if choice == "uploads" else PROJECT_ROOT / config["storage"]["sample_folder"]
    return choice, load_datasets(folder, specs)


def _build_and_save(source_name: str, data: LoadedDatasets, config: dict[str, Any]) -> PromoterGraph:
    """Build and score the graph from loaded data and save it as graph.json."""
    scoring = config["scoring"]
    settings = GraphSettings(
        **config["graph"],
        centrality_weight=float(scoring["centrality_weight"]),
        quality_weight=float(scoring["quality_weight"]),
        promoter_threshold=float(scoring["promoter_threshold"]),
    )
    graph = build_promoter_graph(data, settings, source_name)
    graph.save(_graph_file(config))
    return graph


def _load_graph(tool_context: ToolContext) -> PromoterGraph:
    """Load graph.json, or build it from the auto data source the first time."""
    config = _load_config()
    if _graph_file(config).exists():
        return PromoterGraph.load(_graph_file(config))
    source_name, data = _load_source("auto", tool_context, config)
    if not data.ok:
        raise ValueError(
            f"No graph is built yet and the {source_name} data has errors. "
            "Call build_graph to see them."
        )
    return _build_and_save(source_name, data, config)


def _describe_dataset(
    spec: DatasetSpec,
    sample_folder: Path,
    tool_context: ToolContext,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Save a template CSV (header + 2 sample rows) and describe one dataset."""
    sample_lines = (sample_folder / spec.file_name).read_text(encoding="utf-8").splitlines()
    saved = tool_context.save_artifact(f"template_{spec.file_name}", "\n".join(sample_lines[:3]) + "\n")
    summary = {
        "dataset": spec.name,
        "file_name": spec.file_name,
        "required": spec.required,
        "description": spec.description,
        "columns": [f"{c.name} ({c.kind}{', required' if c.required else ''})" for c in spec.columns],
        "creates": spec.creates,
        "template_url": saved["url"],
    }
    card = {
        "title": spec.file_name,
        "subtitle": f"{'Required' if spec.required else 'Optional'} · {spec.description}",
        "fields": {"Adds to graph": "; ".join(spec.creates), "Template": saved["url"]},
        "table": {
            "columns": ["Column", "Type", "Required", "Example", "Meaning"],
            "rows": [
                [c.name, c.kind, "yes" if c.required else "no", c.example, c.description]
                for c in spec.columns
            ],
        },
    }
    return summary, card


def _save_view(
    tool_context: ToolContext,
    graph: PromoterGraph,
    node_ids: set[str],
    filename: str,
    title: str,
    table: dict[str, Any],
    color_by: str = "role",
    values: dict[str, Any] | None = None,
    focus_id: str = "",
) -> str:
    """Render a graph view, coloured by `values` per node if given, as a chat artifact."""
    nodes, edges = graph.view_payload(node_ids)
    if values is not None:
        for node in nodes:
            node[color_by] = values.get(node["id"])
    subtitle = f"Graph from {graph.meta['source']} data · built {graph.meta['built_at']}"
    page = render_graph_html(nodes, edges, color_by, title, subtitle, table, focus_id)
    return tool_context.save_artifact(filename, page)["url"]


def _communities_card(result: dict[str, Any]) -> dict[str, Any]:
    """Build the detect_communities card: one row per community, plus bridges."""
    rows = [
        [r["community_id"], r["customers"], r["external"], r["promoters"], r["promoter_density"], ", ".join(r["top_members"])]
        for r in result["communities"]
    ]
    bridges = ", ".join(f"{b['customer_id']} ({b['communities_touched']})" for b in result["bridges"])
    return {
        "title": f"Friend-Zone communities · {result['method']}",
        "subtitle": f"{result['community_count']} communities · modularity {result['modularity']}",
        "fields": {
            "Untapped circles (no promoter)": ", ".join(result["untapped_circles"]) or "none",
            "Bridges (circles linked)": bridges or "none",
            "Small groups not listed": result["small_groups"],
        },
        "table": {
            "columns": ["Community", "Customers", "External", "Promoters", "Density", "Top members"],
            "rows": rows,
        },
    }


def _invalid_data_result(source_name: str, data: LoadedDatasets) -> dict[str, Any]:
    """Return the issue list and table when the data cannot be built into a graph."""
    issues = [asdict(issue) for issue in data.issues]
    rows = [[i["level"], i["dataset"], i["message"], "; ".join(i["examples"])] for i in issues]
    return {
        "status": "invalid",
        "source": source_name,
        "issues": issues,
        "card": {
            "title": "Data needs fixing",
            "subtitle": f"{source_name} data · graph not built",
            "table": {"columns": ["Level", "Dataset", "Issue", "Examples"], "rows": rows},
        },
    }


def _brief(row: dict[str, Any]) -> dict[str, Any]:
    """Return the score fields the model needs for one customer."""
    keys = ("customer_id", "promoter_score", "centrality_score", "quality_score", "is_promoter", "community_id", "segment")
    return {key: row[key] for key in keys}


def _score_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a card table of ranked customers."""
    return {
        "columns": ["#", "Customer", "Score", "Centrality", "Quality", "Community", "Promoter"],
        "rows": [
            [
                index,
                row["customer_id"],
                row["promoter_score"],
                row["centrality_score"],
                row["quality_score"],
                row["community_id"],
                "yes" if row["is_promoter"] else "no",
            ]
            for index, row in enumerate(rows, start=1)
        ],
    }


TOOLS = [
    describe_input_format,
    build_graph,
    find_promoters,
    explain_customer_promoter_score,
    compare_centralities,
    detect_communities,
    validate_promoters_against_survey,
    inspect_promoter_graph,
]
