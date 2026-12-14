"""Build the Friend-Zone knowledge graph from validated datasets and score Promoters."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterator

import networkx as nx

from agents.promoter_finder.datasets import LoadedDatasets
from agents.promoter_finder.promoter_metrics import (
    community_labels,
    find_communities,
    weighted_pagerank,
)

FRIEND_LAYER = "friend_zone"
FRIEND_NODE_TYPES = ("Customer", "External")
# These relationships have no direction, so they are stored once per pair.
SYMMETRIC_EDGE_TYPES = ("SHARED_MERCHANT", "SHARED_AREA", "SAME_DISTRICT")
# Friend-zone edge types behind each ranking compared by compare_layers (None = all).
RANKING_LAYERS: dict[str, tuple[str, ...] | None] = {
    "card": ("SHARED_MERCHANT", "SHARED_AREA"),
    "payme": ("PAYME_TRANSFER",),
    "geo": ("SAME_DISTRICT",),
    "combined": None,
}


@dataclass(frozen=True)
class GraphSettings:
    """Values from config.yaml that shape how the graph is built and scored."""

    shared_merchant_min: int
    shared_area_min: int
    district_weight: float
    max_district_members: int
    random_seed: int
    centrality_weight: float
    quality_weight: float
    promoter_threshold: float


@dataclass
class PromoterGraph:
    """The built knowledge graph, one score row per customer, and the build report."""

    graph: nx.MultiDiGraph
    scores: dict[str, dict[str, Any]]
    meta: dict[str, Any]

    def save(self, path: Path) -> None:
        """Write nodes, edges, scores, and the build report as JSON."""
        payload = {
            "meta": self.meta,
            "nodes": [{"id": node, **data} for node, data in self.graph.nodes(data=True)],
            "edges": [
                {"source": source, "target": target, **data}
                for source, target, data in self.graph.edges(data=True)
            ],
            "scores": list(self.scores.values()),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PromoterGraph":
        """Read a graph saved by save()."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        graph = nx.MultiDiGraph()
        for node in payload["nodes"]:
            graph.add_node(node["id"], **{k: v for k, v in node.items() if k != "id"})
        for edge in payload["edges"]:
            attrs = {k: v for k, v in edge.items() if k not in ("source", "target")}
            graph.add_edge(edge["source"], edge["target"], **attrs)
        scores = {row["customer_id"]: row for row in payload["scores"]}
        return cls(graph=graph, scores=scores, meta=payload["meta"])

    def ranked(self) -> list[dict[str, Any]]:
        """Return score rows from the highest promoter score down."""
        return sorted(self.scores.values(), key=lambda row: (-row["promoter_score"], row["customer_id"]))

    def promoter_ids(self) -> set[str]:
        """Return the IDs of customers labelled Promoter."""
        return {cid for cid, row in self.scores.items() if row["is_promoter"]}

    def explain(self, customer_id: str) -> dict[str, Any] | None:
        """Return one customer's score row, strongest ties, community, and reach."""
        if customer_id not in self.scores:
            return None
        friends = friend_graph(self.graph)
        links = [
            {
                "neighbor_id": neighbor,
                "neighbor_type": self.graph.nodes[neighbor]["node_type"],
                "edge_types": self._edge_types_between(customer_id, neighbor),
                "weight": data["weight"],
            }
            for neighbor, data in friends[customer_id].items()
        ]
        links.sort(key=lambda link: (-link["weight"], link["neighbor_id"]))
        community_id = self.scores[customer_id]["community_id"]
        members = [row for row in self.scores.values() if row["community_id"] == community_id]
        return {
            "customer": self.scores[customer_id],
            "top_friend_zone_links": links[:8],
            "community": {
                "community_id": community_id,
                "customers": len(members),
                "promoters": sum(row["is_promoter"] for row in members),
            },
            "reach": self._reach(friends, customer_id),
        }

    def ego_node_ids(self, customer_id: str, merchant_limit: int = 8) -> set[str]:
        """Return a customer, their friend-zone neighbours, and their top merchants."""
        keep = {customer_id} | set(friend_graph(self.graph)[customer_id])
        spend = [
            (data["weight"], merchant)
            for _, merchant, data in self.graph.out_edges(customer_id, data=True)
            if data["edge_type"] == "SPENT_AT"
        ]
        keep |= {merchant for _, merchant in sorted(spend, reverse=True)[:merchant_limit]}
        return keep

    def view_payload(self, node_ids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return view nodes (with score fields and a role) and the edges among them."""
        nodes = []
        for node_id in sorted(node_ids):
            data = self.graph.nodes[node_id]
            score = self.scores.get(node_id, {})
            role = "Promoter" if score.get("is_promoter") else data["node_type"]
            nodes.append({"id": node_id, **data, **score, "role": role})
        edges = [
            {"source": source, "target": target, **data}
            for source, target, data in self.graph.edges(data=True)
            if source in node_ids and target in node_ids
        ]
        return nodes, edges

    def _edge_types_between(self, left: str, right: str) -> list[str]:
        """Return the friend-zone edge types linking two nodes, either direction."""
        types = set()
        for source, target in ((left, right), (right, left)):
            for data in (self.graph.get_edge_data(source, target) or {}).values():
                if data["layer"] == FRIEND_LAYER:
                    types.add(data["edge_type"])
        return sorted(types)

    def _reach(self, friends: nx.Graph, customer_id: str) -> dict[str, dict[str, int]]:
        """Count HSBC customers and External people one and two hops away."""
        hops = nx.single_source_shortest_path_length(friends, customer_id, cutoff=2)
        reach = {"1_hop": Counter(), "2_hop": Counter()}
        for node, distance in hops.items():
            if distance:
                node_type = self.graph.nodes[node]["node_type"]
                reach[f"{distance}_hop"]["customers" if node_type == "Customer" else "external"] += 1
        return {key: {"customers": c["customers"], "external": c["external"]} for key, c in reach.items()}


def build_promoter_graph(data: LoadedDatasets, settings: GraphSettings, source: str) -> PromoterGraph:
    """Turn validated datasets into the scored knowledge graph with a build report."""
    graph = nx.MultiDiGraph()
    notes: list[str] = []

    # Step 1: Apply each dataset's edge rule.
    _add_customers(graph, data.tables["customers"])
    _add_payme_transfers(graph, data.tables.get("payme_transfers", []), notes)
    _add_card_spend(graph, data.tables.get("card_transactions", []))
    _add_shared_merchants(graph, settings.shared_merchant_min)
    _apply_customer_locations(
        graph,
        data.tables.get("customer_locations", []),
        settings.max_district_members,
        settings.district_weight,
        notes,
    )
    _apply_merchant_locations(graph, data.tables.get("merchant_locations", []), notes)
    _add_shared_area(graph, settings.shared_area_min)

    # Step 2: Score every customer, then describe what was built.
    scores = score_customers(graph, settings, data.tables.get("survey", []))
    return PromoterGraph(graph, scores, _build_report(data, graph, scores, source, notes))


def friend_graph(graph: nx.MultiDiGraph, edge_types: tuple[str, ...] | None = None) -> nx.Graph:
    """Collapse friend-zone edges into one undirected edge per pair, weights summed.

    Each edge also gets distance = 1 / weight: a strong tie is a short hop, so
    shortest paths, betweenness, closeness, and trees must use distance, not weight.
    """
    friends = nx.Graph()
    friends.add_nodes_from(_friend_nodes(graph))
    for source, target, data in _friend_edges(graph, edge_types):
        weight = friends.get_edge_data(source, target, {"weight": 0.0})["weight"] + data["weight"]
        friends.add_edge(source, target, weight=weight, distance=1.0 / weight)
    return friends


def friend_digraph(graph: nx.MultiDiGraph, edge_types: tuple[str, ...] | None = None) -> nx.DiGraph:
    """Directed friend-zone graph for PageRank: a transfer points at its receiver."""
    digraph = nx.DiGraph()
    digraph.add_nodes_from(_friend_nodes(graph))
    for source, target, data in _friend_edges(graph, edge_types):
        pairs = [(source, target)]
        if data["edge_type"] in SYMMETRIC_EDGE_TYPES:
            pairs.append((target, source))
        for left, right in pairs:
            weight = digraph.get_edge_data(left, right, {"weight": 0.0})["weight"] + data["weight"]
            digraph.add_edge(left, right, weight=weight)
    return digraph


def score_customers(
    graph: nx.MultiDiGraph,
    settings: GraphSettings,
    survey_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build each customer's score row: score parts, activity, community, survey answer."""
    friends = friend_graph(graph)
    activity = _card_activity(graph)
    scored = promoter_scores(graph, friend_digraph(graph), activity, settings)
    community_of = community_labels(find_communities(friends, "louvain", settings.random_seed))
    nps = {row["customer_id"]: row["nps_score"] for row in survey_rows}
    rows = {}
    for cid, score in scored.items():
        node = graph.nodes[cid]
        txn_count, spend = activity.get(cid, (0, 0.0))
        rows[cid] = {
            "customer_id": cid,
            "segment": node["segment"],
            "district_id": node.get("district_id"),
            **score,
            "card_txn_count": txn_count,
            "card_spend": round(spend, 2),
            "digital_logins_30d": node["digital_logins_30d"],
            "product_count": node["product_count"],
            "friend_zone_degree": friends.degree(cid),
            "community_id": community_of[cid],
            "nps_score": nps.get(cid),
            "survey_label": _nps_label(nps.get(cid)),
        }
    return rows


def _nps_label(score: int | None) -> str | None:
    """Apply the NPS convention: 9-10 promoter, 7-8 passive, 0-6 detractor."""
    if score is None:
        return None
    if score >= 9:
        return "promoter"
    return "passive" if score >= 7 else "detractor"


def promoter_scores(
    graph: nx.MultiDiGraph,
    digraph: nx.DiGraph,
    activity: dict[str, tuple[int, float]],
    settings: GraphSettings,
) -> dict[str, dict[str, Any]]:
    """Score customers: centrality_weight * PageRank + quality_weight * quality."""
    customers = customer_ids(graph)
    pagerank = weighted_pagerank(digraph)
    centrality = _normalize({cid: pagerank.get(cid, 0.0) for cid in customers})
    quality = _normalize({cid: _quality_value(graph.nodes[cid], activity.get(cid, (0, 0.0))) for cid in customers})
    rows = {}
    for cid in customers:
        score = settings.centrality_weight * centrality[cid] + settings.quality_weight * quality[cid]
        rows[cid] = {
            "promoter_score": round(score, 4),
            "centrality_score": round(centrality[cid], 4),
            "quality_score": round(quality[cid], 4),
            "is_promoter": score >= settings.promoter_threshold,
        }
    return rows


def compare_layer_rankings(
    graph: nx.MultiDiGraph,
    settings: GraphSettings,
    top_n: int,
) -> dict[str, Any]:
    """Rank promoters on each layer's ties; compare the top-N sets by Jaccard overlap."""
    activity = _card_activity(graph)
    top: dict[str, list[str]] = {}
    for layer, edge_types in RANKING_LAYERS.items():
        scores = promoter_scores(graph, friend_digraph(graph, edge_types), activity, settings)
        top[layer] = sorted(scores, key=lambda cid: (-scores[cid]["promoter_score"], cid))[:top_n]
    overlap, shared_counts = {}, {}
    for index, left in enumerate(RANKING_LAYERS):
        for right in list(RANKING_LAYERS)[index + 1 :]:
            shared, either = set(top[left]) & set(top[right]), set(top[left]) | set(top[right])
            shared_counts[f"{left} vs {right}"] = len(shared)
            overlap[f"{left} vs {right}"] = round(len(shared) / len(either), 4) if either else 0.0
    unique = {
        layer: sorted(set(ids) - {cid for other, other_ids in top.items() if other != layer for cid in other_ids})
        for layer, ids in top.items()
    }
    return {"top": top, "shared_in_top_n": shared_counts, "jaccard_overlap": overlap, "unique": unique}


def customer_ids(graph: nx.MultiDiGraph) -> list[str]:
    """Return the sorted IDs of Customer nodes."""
    return sorted(node for node, data in graph.nodes(data=True) if data["node_type"] == "Customer")


def _friend_nodes(graph: nx.MultiDiGraph) -> list[str]:
    """Return the sorted IDs of people: customers and External counterparties."""
    return sorted(node for node, data in graph.nodes(data=True) if data["node_type"] in FRIEND_NODE_TYPES)


def _friend_edges(
    graph: nx.MultiDiGraph,
    edge_types: tuple[str, ...] | None,
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield friend-zone edges, optionally only of the given edge types."""
    for source, target, data in graph.edges(data=True):
        if data["layer"] == FRIEND_LAYER and (edge_types is None or data["edge_type"] in edge_types):
            yield source, target, data


def _add_customers(graph: nx.MultiDiGraph, rows: list[dict[str, Any]]) -> None:
    """Add one Customer node per customers.csv row, labelled by its ID."""
    for row in rows:
        graph.add_node(
            row["customer_id"],
            node_type="Customer",
            label=row["customer_id"],
            segment=row["segment"],
            product_count=row["product_count"],
            digital_logins_30d=row["digital_logins_30d"],
            tenure_months=row["tenure_months"],
        )


def _add_payme_transfers(graph: nx.MultiDiGraph, rows: list[dict[str, Any]], notes: list[str]) -> None:
    """Add one PAYME_TRANSFER edge per sender and receiver; unknown IDs become External."""
    amounts: dict[tuple[str, str], list[float]] = defaultdict(list)
    self_transfers = 0
    for row in rows:
        if row["sender_id"] == row["receiver_id"]:
            self_transfers += 1
            continue
        amounts[(row["sender_id"], row["receiver_id"])].append(row["amount"])
    for (sender, receiver), pair_amounts in sorted(amounts.items()):
        for person in (sender, receiver):
            if person not in graph:
                graph.add_node(person, node_type="External", label=person)
        graph.add_edge(
            sender,
            receiver,
            edge_type="PAYME_TRANSFER",
            layer=FRIEND_LAYER,
            weight=float(len(pair_amounts)),
            amount=round(sum(pair_amounts), 2),
        )
    if self_transfers:
        notes.append(f"{self_transfers} PayMe transfers had the same sender and receiver; skipped.")


def _add_card_spend(graph: nx.MultiDiGraph, rows: list[dict[str, Any]]) -> None:
    """Add Merchant nodes and one SPENT_AT edge per customer and merchant."""
    amounts: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        merchant = row["merchant_id"]
        if merchant not in graph:
            label = row["merchant_name"] or merchant
            graph.add_node(merchant, node_type="Merchant", label=label, mcc_category=row["mcc_category"])
        amounts[(row["customer_id"], merchant)].append(row["amount"])
    for (cid, merchant), pair_amounts in sorted(amounts.items()):
        graph.add_edge(
            cid,
            merchant,
            edge_type="SPENT_AT",
            layer="credit_card",
            weight=float(len(pair_amounts)),
            amount=round(sum(pair_amounts), 2),
        )


def _add_shared_merchants(graph: nx.MultiDiGraph, minimum: int) -> None:
    """Link customers who shop at `minimum` or more of the same merchants."""
    merchants_of: dict[str, set[str]] = defaultdict(set)
    for cid, merchant, data in graph.edges(data=True):
        if data["edge_type"] == "SPENT_AT":
            merchants_of[cid].add(merchant)
    ordered = sorted(merchants_of)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            shared = len(merchants_of[left] & merchants_of[right])
            if shared >= minimum:
                graph.add_edge(left, right, edge_type="SHARED_MERCHANT", layer=FRIEND_LAYER, weight=float(shared))


def _apply_customer_locations(
    graph: nx.MultiDiGraph,
    rows: list[dict[str, Any]],
    max_members: int,
    weight: float,
    notes: list[str],
) -> None:
    """Attach district_id to customers; link pairs only inside small districts."""
    members: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        cid = row["customer_id"]
        if cid not in graph:
            continue
        graph.nodes[cid]["district_id"] = row["district_id"]
        if row.get("building_id") is not None:
            graph.nodes[cid]["building_id"] = row["building_id"]
        if row.get("lat") is not None:
            graph.nodes[cid]["lat"] = row["lat"]
        if row.get("lon") is not None:
            graph.nodes[cid]["lon"] = row["lon"]
        members[row["district_id"]].append(cid)

    for district_id, people in sorted(members.items()):
        ordered = sorted(set(people))
        if len(ordered) > max_members:
            notes.append(
                f"District {district_id} has {len(ordered)} customers "
                f"(over max_district_members={max_members}); skipped SAME_DISTRICT edges."
            )
            continue
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                graph.add_edge(
                    left,
                    right,
                    edge_type="SAME_DISTRICT",
                    layer=FRIEND_LAYER,
                    weight=weight,
                    district_id=district_id,
                )


def _apply_merchant_locations(
    graph: nx.MultiDiGraph,
    rows: list[dict[str, Any]],
    notes: list[str],
) -> None:
    """Attach district_id to known merchants; skip IDs that are not in the card graph."""
    unknown = 0
    for row in rows:
        merchant = row["merchant_id"]
        if merchant not in graph or graph.nodes[merchant].get("node_type") != "Merchant":
            unknown += 1
            continue
        graph.nodes[merchant]["district_id"] = row["district_id"]
        if row.get("lat") is not None:
            graph.nodes[merchant]["lat"] = row["lat"]
        if row.get("lon") is not None:
            graph.nodes[merchant]["lon"] = row["lon"]
    if unknown:
        notes.append(f"{unknown} merchant_locations rows named unknown merchants; skipped.")


def _add_shared_area(graph: nx.MultiDiGraph, minimum: int) -> None:
    """Link customers who spend in `minimum` or more of the same merchant districts."""
    districts_of: dict[str, set[str]] = defaultdict(set)
    for cid, merchant, data in graph.edges(data=True):
        if data["edge_type"] != "SPENT_AT":
            continue
        district = graph.nodes[merchant].get("district_id")
        if district:
            districts_of[cid].add(district)
    ordered = sorted(districts_of)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            shared = districts_of[left] & districts_of[right]
            if len(shared) >= minimum:
                graph.add_edge(
                    left,
                    right,
                    edge_type="SHARED_AREA",
                    layer=FRIEND_LAYER,
                    weight=float(len(shared)),
                    shared_districts=len(shared),
                )


def _card_activity(graph: nx.MultiDiGraph) -> dict[str, tuple[int, float]]:
    """Return each customer's card transaction count and total spend."""
    activity: dict[str, tuple[int, float]] = {}
    for cid, _, data in graph.edges(data=True):
        if data["edge_type"] == "SPENT_AT":
            count, spend = activity.get(cid, (0, 0.0))
            activity[cid] = (count + int(data["weight"]), spend + data["amount"])
    return activity


def _quality_value(node: dict[str, Any], activity: tuple[int, float]) -> float:
    """Compress banking activity signals into one raw quality value."""
    txn_count, spend = activity
    return (
        0.35 * math.log1p(txn_count)
        + 0.35 * math.log1p(spend)
        + 0.20 * math.log1p(node["digital_logins_30d"])
        + 0.10 * node["product_count"]
    )


def _normalize(values: dict[str, float]) -> dict[str, float]:
    """Min-max normalize a numeric map into 0..1 scores."""
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    if high <= low:
        return {key: 0.0 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


def _build_report(
    data: LoadedDatasets,
    graph: nx.MultiDiGraph,
    scores: dict[str, dict[str, Any]],
    source: str,
    notes: list[str],
) -> dict[str, Any]:
    """Summarize the build: source, counts by node type, edge type, layer, and dates."""
    warnings = [asdict(issue) for issue in data.issues if issue.level == "warning"]
    warnings += [{"dataset": "graph", "level": "warning", "message": note, "examples": []} for note in notes]
    return {
        "source": source,
        "source_folder": str(data.source_folder),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_counts": {name: len(rows) for name, rows in data.tables.items()},
        "node_counts": dict(sorted(Counter(d["node_type"] for _, d in graph.nodes(data=True)).items())),
        "edge_counts": dict(sorted(Counter(d["edge_type"] for _, _, d in graph.edges(data=True)).items())),
        "layer_counts": dict(sorted(Counter(d["layer"] for _, _, d in graph.edges(data=True)).items())),
        "date_ranges": _date_ranges(data.tables),
        "promoter_count": sum(row["is_promoter"] for row in scores.values()),
        "warnings": warnings,
    }


def _date_ranges(tables: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, str]]:
    """Return the first and last date of every dataset that has timestamps."""
    ranges = {}
    for name, rows in tables.items():
        times = [value for row in rows for value in row.values() if isinstance(value, datetime)]
        if times:
            ranges[name] = {"from": min(times).date().isoformat(), "to": max(times).date().isoformat()}
    return ranges
