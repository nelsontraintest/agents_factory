"""Tools for the Promoter Finder knowledge-graph agent."""

import csv
from dataclasses import asdict
from datetime import timedelta
import io
from pathlib import Path
import re
from typing import Any

import networkx as nx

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
    compare_layer_rankings,
    friend_digraph,
    friend_graph,
)
from agents.promoter_finder.promoter_metrics import (
    CENTRALITIES,
    COMMUNITY_METHODS,
    backbone_tree,
    bill_split_hosts,
    community_labels,
    find_bridges,
    find_communities,
    modularity,
    predict_links,
    rank_centralities,
    referral_tree,
    summarize_communities,
    survey_overlap,
    weighted_pagerank,
)
from agents.promoter_finder.promoter_viz import render_graph_html
from agents.promoter_finder.shortlists import ShortlistStore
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
    return {"status": "ok", "detail": detail, "card": _explain_card(clean_id, detail)}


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
    keys = ("customer_id", *CENTRALITIES, "times_in_top_n")
    table = {"columns": ["Customer", *CENTRALITIES, f"Times in top {limit}"], "rows": [[row[k] for k in keys] for row in rows[:limit]]}
    url = _save_view(
        tool_context, graph, set(friends), "centralities.html", "Centrality agreement",
        table, color_by="times_in_top_n", values={row["customer_id"]: row["times_in_top_n"] for row in rows},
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
    graph = _load_graph(tool_context)
    friends = friend_graph(graph.graph)
    communities = find_communities(friends, choice, _seed())
    community_of = community_labels(communities)
    result = _community_result(choice, friends, communities, community_of, graph.scores)
    card = _communities_card(result)
    result["view_url"] = _save_view(
        tool_context, graph, set(friends), f"communities_{choice}.html", card["title"],
        card["table"], color_by="community", values=community_of,
    )
    card["fields"]["Open view"] = result["view_url"]
    return {**result, "card": card}


def predict_relationships(
    tool_context: ToolContext,
    customer_id: str = "",
    top_n: int = 10,
) -> dict[str, Any]:
    """Suggest likely missing ties: people not linked yet who share friends.

    Scores pairs by Adamic-Adar, Jaccard, and resource allocation on the Friend-Zone
    graph (customers and External people). Give customer_id for one customer's
    suggestions, or leave it empty for the top pairs overall. A pair with exactly one
    Promoter names the other side as a referral target.
    """
    graph = _load_graph(tool_context)
    focus = customer_id.strip() or None
    if focus and focus not in graph.scores:
        return {"error": f"Customer '{focus}' is not in the graph."}
    pairs = predict_links(friend_graph(graph.graph), focus, graph.promoter_ids(), _clamp_top_n(top_n))
    rows = [
        [*p["pair"], p["adamic_adar"], p["jaccard"], p["resource_allocation"], len(p["common_friends"]), p["referral_target"] or ""]
        for p in pairs
    ]
    return {
        "status": "ok",
        "customer_id": focus,
        "pairs": pairs,
        "referral_targets": [p["referral_target"] for p in pairs if p["referral_target"]],
        "card": {
            "title": f"Predicted ties · {focus or 'all customers'}",
            "subtitle": "Unlinked pairs ranked by Adamic-Adar (shared friends, rare friends count more)",
            "table": {
                "columns": ["Person A", "Person B", "Adamic-Adar", "Jaccard", "Resource alloc.", "Common friends", "Referral target"],
                "rows": rows,
            },
        },
    }


def build_tree(
    tool_context: ToolContext,
    kind: str = "backbone",
    customer_id: str = "",
    hops: int = 2,
) -> dict[str, Any]:
    """Show a tree view of the Friend-Zone graph.

    kind='backbone': the strongest-tie skeleton (maximum spanning tree) and its hubs.
    kind='referral': everyone customer_id reaches within hops (max 3) along strongest
    ties, split into HSBC customers and External people, with non-Promoters in reach.
    """
    choice = kind.strip().lower() or "backbone"
    if choice not in ("backbone", "referral"):
        return {"error": "kind must be 'backbone' or 'referral'."}
    graph = _load_graph(tool_context)
    friends = friend_graph(graph.graph)
    if choice == "backbone":
        return _backbone_result(tool_context, graph, friends)
    root = customer_id.strip()
    if root not in graph.scores:
        return {"error": "kind='referral' needs the customer_id of a customer in the graph."}
    return _referral_result(tool_context, graph, friends, root, hops)


def find_bill_split_hosts(
    tool_context: ToolContext,
    window_hours: int = 6,
    top_n: int = 10,
) -> dict[str, Any]:
    """Find customers who host group meals and get paid back by friends over PayMe.

    A bill split is a dining card payment followed within window_hours by PayMe
    transfers to the payer from 2+ different people. Ranks hosts by bill splits, then
    by distinct friends who paid them back. Keep window_hours at 6 unless the user
    names a window; wider windows count ordinary transfers as repayments.
    """
    config = _load_config()
    rules = config["bill_split"]
    hours = max(1, min(int(window_hours), int(rules["max_window_hours"])))
    graph = _load_graph(tool_context)
    _, data = _load_source(graph.meta["source"], tool_context, config)
    if not {"card_transactions", "payme_transfers"} <= set(data.tables):
        return {"error": "Bill splits need both card_transactions.csv and payme_transfers.csv."}
    hosts = bill_split_hosts(
        data.tables["card_transactions"], data.tables["payme_transfers"],
        rules["dining_categories"], timedelta(hours=hours), int(rules["min_friends"]),
    )
    rows = hosts[: _clamp_top_n(top_n)]
    return {
        "status": "ok",
        "window_hours": hours,
        "host_count": len(hosts),
        "hosts": rows,
        "card": _bill_split_card(rows, len(hosts), hours, rules, graph.promoter_ids()),
    }


def compare_layers(tool_context: ToolContext, top_n: int = 10) -> dict[str, Any]:
    """Compare promoter rankings built from card ties only, PayMe only, and all combined.

    The card layer uses shared merchants and shared spend areas. The geo layer uses
    SAME_DISTRICT home-area ties. Returns the top N per layer, how many customers each
    pair of top-N lists shares, their Jaccard overlap (shared / either, 0 to 1), and
    customers top N in one layer only.
    """
    limit = _clamp_top_n(top_n)
    graph = _load_graph(tool_context)
    result = compare_layer_rankings(graph.graph, _settings(_load_config()), limit)
    top = result["top"]
    rows = [[rank + 1, *(ids[rank] if rank < len(ids) else "" for ids in top.values())] for rank in range(limit)]
    fields = {
        f"{pair}": f"{result['shared_in_top_n'][pair]} of {limit} shared · Jaccard {value}"
        for pair, value in result["jaccard_overlap"].items()
    }
    fields.update({f"Only in {layer}": ", ".join(ids) or "none" for layer, ids in result["unique"].items()})
    return {
        "status": "ok",
        "top_n": limit,
        **result,
        "card": {
            "title": "Promoter ranking by layer",
            "subtitle": f"Top {limit} per layer · overlap = shared / combined customers",
            "fields": fields,
            "table": {"columns": ["Rank", *top], "rows": rows},
        },
    }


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
    shown = _score_table([row for row in graph.ranked() if row["customer_id"] in node_ids][:10])
    url = _save_view(tool_context, graph, node_ids, f"inspect_{mode}_{focus}.html", f"Promoter graph · {mode} view", shown, focus_id=focus)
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


def save_shortlist(
    tool_context: ToolContext,
    name: str,
    customer_ids: list[str],
    reason: str,
) -> dict[str, Any]:
    """Save customers the analyst picked as a named shortlist for action.

    Call it after the user chooses customers. Saving the same name again replaces that
    shortlist. Every ID must be a customer in the graph, or nothing is saved. Returns a
    CSV download URL with each customer's promoter score, community, and the reason.
    """
    clean_name = name.strip()
    ids = list(dict.fromkeys(cid.strip() for cid in customer_ids if cid.strip()))
    if not clean_name or not ids:
        return {"error": "Give a shortlist name and at least one customer_id."}
    graph = _load_graph(tool_context)
    unknown = [cid for cid in ids if cid not in graph.scores]
    if unknown:
        return {"error": f"Not customers in the graph: {', '.join(unknown)}. Nothing was saved."}
    members = [graph.scores[cid] for cid in ids]
    saved = _shortlists().save(clean_name, reason.strip(), members)
    csv_url = tool_context.save_artifact(f"shortlist_{_slug(clean_name)}.csv", _shortlist_csv(members, reason.strip()))["url"]
    return {
        "status": "saved",
        **saved,
        "customer_ids": ids,
        "csv_url": csv_url,
        "card": {
            "title": f"Shortlist saved · {clean_name}",
            "subtitle": reason.strip(),
            "fields": {"Customers": len(ids), "Download CSV": csv_url},
            "table": _score_table(members),
        },
    }


def list_shortlists() -> dict[str, Any]:
    """List saved shortlists: name, number of customers, reason, and when it was saved."""
    shortlists = _shortlists().list_all()
    return {
        "status": "ok",
        "count": len(shortlists),
        "shortlists": shortlists,
        "card": {
            "title": "Saved shortlists",
            "subtitle": f"{len(shortlists)} saved",
            "table": {
                "columns": ["Name", "Customers", "Reason", "Saved at"],
                "rows": [[s["name"], s["count"], s["reason"], s["created_at"]] for s in shortlists],
            },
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


def _shortlists() -> ShortlistStore:
    """Open the shortlist database named in config.yaml."""
    return ShortlistStore(PROJECT_ROOT / _load_config()["storage"]["shortlist_db"])


def _shortlist_csv(members: list[dict[str, Any]], reason: str) -> str:
    """Write shortlist members as CSV text: id, promoter_score, community, reason."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "promoter_score", "community", "reason"])
    writer.writerows([row["customer_id"], row["promoter_score"], row["community_id"], reason] for row in members)
    return buffer.getvalue()


def _slug(text: str) -> str:
    """Turn a shortlist name into a safe file-name part."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "shortlist"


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


def _settings(config: dict[str, Any]) -> GraphSettings:
    """Collect the graph-building and scoring settings from config.yaml."""
    scoring = config["scoring"]
    return GraphSettings(
        **config["graph"],
        centrality_weight=float(scoring["centrality_weight"]),
        quality_weight=float(scoring["quality_weight"]),
        promoter_threshold=float(scoring["promoter_threshold"]),
    )


def _build_and_save(source_name: str, data: LoadedDatasets, config: dict[str, Any]) -> PromoterGraph:
    """Build and score the graph from loaded data and save it as graph.json."""
    graph = build_promoter_graph(data, _settings(config), source_name)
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
    edges: list[dict[str, Any]] | None = None,
) -> str:
    """Render a graph view as a chat artifact: colour by `values`, draw `edges` if given."""
    nodes, graph_edges = graph.view_payload(node_ids)
    edges = graph_edges if edges is None else edges
    if values is not None:
        for node in nodes:
            node[color_by] = values.get(node["id"])
    subtitle = f"Graph from {graph.meta['source']} data · built {graph.meta['built_at']}"
    page = render_graph_html(nodes, edges, color_by, title, subtitle, table, focus_id)
    return tool_context.save_artifact(filename, page)["url"]


def _backbone_result(tool_context: ToolContext, graph: PromoterGraph, friends: nx.Graph) -> dict[str, Any]:
    """Build the strongest-tie backbone, list its hubs, and save its view."""
    tree = backbone_tree(friends)
    by_degree = sorted(tree.degree(), key=lambda item: (-item[1], item[0]))
    hubs = [
        {"id": node, "node_type": graph.graph.nodes[node]["node_type"], "tree_degree": degree, "is_promoter": node in graph.promoter_ids()}
        for node, degree in by_degree[: _clamp_top_n(_load_config()["scoring"]["default_top_n"])]
    ]
    table = {
        "columns": ["Hub", "Type", "Tree links", "Promoter"],
        "rows": [[h["id"], h["node_type"], h["tree_degree"], "yes" if h["is_promoter"] else "no"] for h in hubs],
    }
    edges = [_tree_edge(left, right, data["weight"], "BACKBONE") for left, right, data in tree.edges(data=True)]
    url = _save_view(tool_context, graph, set(tree), "tree_backbone.html", "Strongest-tie backbone", table, edges=edges)
    return {
        "status": "ok",
        "kind": "backbone",
        "tree_edges": tree.number_of_edges(),
        "components": nx.number_connected_components(tree),
        "hubs": hubs,
        "view_url": url,
        "card": {"title": "Strongest-tie backbone", "subtitle": "Maximum spanning tree on tie strength", "fields": {"Open view": url}, "table": table},
    }


def _referral_result(
    tool_context: ToolContext,
    graph: PromoterGraph,
    friends: nx.Graph,
    root: str,
    hops: int,
) -> dict[str, Any]:
    """Build the referral tree from root, count reach per hop, and save its view."""
    limit = max(1, min(int(hops), int(_load_config()["trees"]["max_hops"])))
    tree = referral_tree(friends, root, limit)
    by_hop = _reach_by_hop(tree, set(graph.scores), limit)
    targets = sorted(n for n in tree if n != root and n in graph.scores and not graph.scores[n]["is_promoter"])
    table = {"columns": ["Hop", "HSBC customers", "External"], "rows": [[r["hop"], r["customers"], r["external"]] for r in by_hop]}
    edges = [
        _tree_edge(info["parent"], node, friends[node][info["parent"]]["weight"], "REFERRAL")
        for node, info in tree.items()
        if info["parent"]
    ]
    url = _save_view(
        tool_context, graph, set(tree), f"tree_referral_{root}.html", f"Referral reach of {root}",
        table, color_by="hop", values={node: info["hop"] for node, info in tree.items()}, focus_id=root, edges=edges,
    )
    return {
        "status": "ok",
        "kind": "referral",
        "customer_id": root,
        "hops": limit,
        "reach_by_hop": by_hop,
        "non_promoter_customers_in_reach": targets,
        "view_url": url,
        "card": {
            "title": f"Referral reach · {root}",
            "subtitle": f"Within {limit} hops along strongest ties",
            "fields": {"Non-Promoter customers in reach": len(targets), "Open view": url},
            "table": table,
        },
    }


def _reach_by_hop(tree: dict[str, dict[str, Any]], customer_ids: set[str], hops: int) -> list[dict[str, int]]:
    """Count HSBC customers and External people reached at each hop of a referral tree."""
    by_hop = []
    for hop in range(1, hops + 1):
        reached = [node for node, info in tree.items() if info["hop"] == hop]
        customers = sum(node in customer_ids for node in reached)
        by_hop.append({"hop": hop, "customers": customers, "external": len(reached) - customers})
    return by_hop


def _explain_card(customer_id: str, detail: dict[str, Any]) -> dict[str, Any]:
    """Build the explain card: score parts, community, reach, and strongest ties."""
    row, community, reach = detail["customer"], detail["community"], detail["reach"]
    links = [
        [link["neighbor_id"], link["neighbor_type"], ", ".join(link["edge_types"]), link["weight"]]
        for link in detail["top_friend_zone_links"]
    ]
    return {
        "title": customer_id,
        "subtitle": f"Promoter score {row['promoter_score']} · {'Promoter' if row['is_promoter'] else 'not a Promoter'}",
        "fields": {
            "Centrality (0-1)": row["centrality_score"],
            "Quality (0-1)": row["quality_score"],
            "Community": f"{community['community_id']} · {community['promoters']} promoters of {community['customers']}",
            "Reach, 1 hop": f"{reach['1_hop']['customers']} customers, {reach['1_hop']['external']} external",
            "Reach, 2 hops": f"{reach['2_hop']['customers']} customers, {reach['2_hop']['external']} external",
        },
        "table": {"columns": ["Linked to", "Type", "Via", "Strength"], "rows": links},
    }


def _community_result(
    method: str,
    friends: nx.Graph,
    communities: list[set[str]],
    community_of: dict[str, str],
    scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize communities: modularity, listed circles, untapped circles, bridges."""
    limits = _load_config()["communities"]
    rows = summarize_communities(communities, scores)
    listed = [row for row in rows if row["customers"] >= limits["min_customers"]]
    return {
        "status": "ok",
        "method": method,
        "modularity": modularity(friends, communities),
        "community_count": len(listed),
        "small_groups": len(rows) - len(listed),
        "communities": listed,
        "untapped_circles": [row["community_id"] for row in listed if row["promoters"] == 0],
        "bridges": find_bridges(friends, community_of, set(scores), limits["bridge_count"]),
    }


def _bill_split_card(
    rows: list[dict[str, Any]],
    host_count: int,
    hours: int,
    rules: dict[str, Any],
    promoter_ids: set[str],
) -> dict[str, Any]:
    """Build the bill-split card: one row per host, marking Promoters."""
    table = [
        [h["customer_id"], h["events"], h["distinct_friends"], h["repaid_total"], h["last_event"], "yes" if h["customer_id"] in promoter_ids else "no"]
        for h in rows
    ]
    return {
        "title": "Bill-split hosts",
        "subtitle": f"Dining paid by card, repaid by {rules['min_friends']}+ people over PayMe within {hours} h",
        "fields": {"Hosts found": host_count, "Dining categories": ", ".join(rules["dining_categories"])},
        "table": {"columns": ["Host", "Bill splits", "Distinct friends", "Repaid (HKD)", "Last", "Promoter"], "rows": table},
    }


def _tree_edge(source: str, target: str, weight: float, edge_type: str) -> dict[str, Any]:
    """Describe one tree edge for a graph view."""
    return {"source": source, "target": target, "weight": weight, "layer": "friend_zone", "edge_type": edge_type}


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
    predict_relationships,
    build_tree,
    find_bill_split_hosts,
    compare_layers,
    validate_promoters_against_survey,
    inspect_promoter_graph,
    save_shortlist,
    list_shortlists,
]
