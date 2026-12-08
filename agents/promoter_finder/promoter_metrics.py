"""Graph analyses on the Friend-Zone graph: communities, bridges, survey overlap."""

from typing import Any, Callable, Iterable

import networkx as nx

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


def detect_communities(friends: nx.Graph, method: str, seed: int) -> list[set[str]]:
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


def _ordered_ids(communities: list[set[str]]) -> list[str]:
    """Return the community IDs in the same order community_labels assigns them."""
    return [f"COMM-{index:02d}" for index in range(1, len(communities) + 1)]
