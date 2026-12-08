"""Graph analyses on the Friend-Zone graph: centralities, communities, bridges, survey."""

from typing import Any, Callable, Iterable

import networkx as nx

CENTRALITIES = ("degree", "strength", "pagerank", "eigenvector", "betweenness", "closeness", "k_core")

# Each method returns groups of node IDs; seeded ones repeat for the same graph.
COMMUNITY_METHODS: dict[str, Callable[[nx.Graph, int], Iterable[Iterable[str]]]] = {
    "louvain": lambda friends, seed: nx.community.louvain_communities(
        friends, weight="weight", seed=seed
    ),
    "greedy_modularity": lambda friends, seed: nx.community.greedy_modularity_communities(
        friends, weight="weight"
    ),
    "label_propagation": lambda friends, seed: nx.community.asyn_lpa_communities(
        friends, weight="weight", seed=seed
    ),
}


def find_communities(friends: nx.Graph, method: str, seed: int) -> list[set[str]]:
    """Split the friend graph into communities, largest first, in a stable order."""
    if friends.number_of_edges() == 0:
        groups: Iterable[Iterable[str]] = [{node} for node in friends]
    else:
        groups = COMMUNITY_METHODS[method](friends, seed)
    return sorted((set(group) for group in groups), key=lambda group: (-len(group), min(group)))


def community_labels(communities: list[set[str]]) -> dict[str, str]:
    """Map each node to its community ID, COMM-01 being the largest."""
    return {
        node: community_id
        for community_id, members in zip(_ordered_ids(communities), communities)
        for node in members
    }


def weighted_pagerank(
    graph: nx.DiGraph,
    damping: float = 0.85,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Weighted PageRank by power iteration (nx.pagerank needs SciPy, not installed)."""
    nodes = list(graph.nodes())
    if not nodes:
        return {}
    count = len(nodes)
    rank = {node: 1.0 / count for node in nodes}
    out_weight = {node: graph.out_degree(node, weight="weight") for node in nodes}
    for _ in range(max_iter):
        dangling = sum(rank[node] for node in nodes if out_weight[node] == 0)
        new_rank = {node: (1.0 - damping + damping * dangling) / count for node in nodes}
        for source, target, data in graph.edges(data=True):
            new_rank[target] += damping * rank[source] * data["weight"] / out_weight[source]
        change = sum(abs(new_rank[node] - rank[node]) for node in nodes)
        rank = new_rank
        if change < tol:
            break
    return rank


def rank_centralities(
    friends: nx.Graph,
    pagerank: dict[str, float],
    customer_ids: list[str],
    top_n: int,
) -> list[dict[str, Any]]:
    """Rank customers on every centrality and count how often each is in the top N."""
    values = {
        "degree": dict(friends.degree()),
        "strength": dict(friends.degree(weight="weight")),
        "pagerank": pagerank,
        "eigenvector": nx.eigenvector_centrality(friends, max_iter=1000, weight="weight"),
        "betweenness": betweenness(friends),
        "closeness": nx.closeness_centrality(friends, distance="distance"),
        "k_core": nx.core_number(friends),
    }
    ranks = {name: _competition_ranks(values[name], customer_ids) for name in CENTRALITIES}
    rows = []
    for cid in customer_ids:
        row: dict[str, Any] = {"customer_id": cid, **{name: ranks[name][cid] for name in CENTRALITIES}}
        row["times_in_top_n"] = sum(ranks[name][cid] <= top_n for name in CENTRALITIES)
        rows.append(row)
    rows.sort(key=lambda row: (-row["times_in_top_n"], row["pagerank"], row["customer_id"]))
    return rows


def modularity(friends: nx.Graph, communities: list[set[str]]) -> float:
    """How much more tightly linked the communities are inside than chance (-0.5 to 1)."""
    if friends.number_of_edges() == 0:
        return 0.0
    return round(nx.community.modularity(friends, communities, weight="weight"), 4)


def betweenness(friends: nx.Graph) -> dict[str, float]:
    """Share of shortest paths through each node, with distance = 1 / tie strength."""
    return nx.betweenness_centrality(friends, weight="distance")


def find_bridges(
    friends: nx.Graph,
    community_of: dict[str, str],
    customer_ids: set[str],
    top_n: int,
) -> list[dict[str, Any]]:
    """Rank customers who link two or more communities by betweenness."""
    between = betweenness(friends)
    rows = []
    for node in customer_ids:
        touched = {community_of[neighbor] for neighbor in friends[node]}
        if len(touched | {community_of[node]}) < 2:
            continue
        rows.append(
            {
                "customer_id": node,
                "betweenness": round(between[node], 4),
                "communities_touched": len(touched | {community_of[node]}),
            }
        )
    rows.sort(key=lambda row: (-row["betweenness"], row["customer_id"]))
    return rows[:top_n]


def summarize_communities(
    communities: list[set[str]],
    scores: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Describe each community: customers, External people, promoters, top members."""
    rows = []
    for community_id, members in zip(_ordered_ids(communities), communities):
        customers = sorted(member for member in members if member in scores)
        promoters = [cid for cid in customers if scores[cid]["is_promoter"]]
        top = sorted(customers, key=lambda cid: (-scores[cid]["promoter_score"], cid))[:3]
        rows.append(
            {
                "community_id": community_id,
                "customers": len(customers),
                "external": len(members) - len(customers),
                "promoters": len(promoters),
                "promoter_density": round(len(promoters) / len(customers), 2) if customers else 0.0,
                "top_members": top,
            }
        )
    return rows


def survey_overlap(scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare graph Promoter labels with surveyed NPS Promoters (scores 9-10)."""
    surveyed = [row for row in scores.values() if row["nps_score"] is not None]
    if not surveyed:
        return {"surveyed_count": 0, "note": "No surveyed customers in the graph."}
    true_pos = sum(row["is_promoter"] and row["survey_label"] == "promoter" for row in surveyed)
    false_pos = sum(row["is_promoter"] and row["survey_label"] != "promoter" for row in surveyed)
    false_neg = sum(not row["is_promoter"] and row["survey_label"] == "promoter" for row in surveyed)
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "surveyed_count": len(surveyed),
        "survey_promoters": sum(row["survey_label"] == "promoter" for row in surveyed),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": true_pos,
        "false_positives": false_pos,
        "false_negatives": false_neg,
    }


def _competition_ranks(values: dict[str, float], ids: list[str]) -> dict[str, int]:
    """Rank 1 is the highest value; tied values share the better rank (1, 2, 2, 4)."""
    ordered = sorted((round(values[node], 9) for node in ids), reverse=True)
    first_position: dict[float, int] = {}
    for position, value in enumerate(ordered, start=1):
        first_position.setdefault(value, position)
    return {node: first_position[round(values[node], 9)] for node in ids}


def _ordered_ids(communities: list[set[str]]) -> list[str]:
    """Return the community IDs in the same order community_labels assigns them."""
    return [f"COMM-{index:02d}" for index in range(1, len(communities) + 1)]
