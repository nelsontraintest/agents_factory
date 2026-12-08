"""Friend-Zone analyses: centralities, communities, links, trees, bill splits, survey."""

from collections import defaultdict
from datetime import timedelta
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


def predict_links(
    friends: nx.Graph,
    focus: str | None,
    promoter_ids: set[str],
    top_n: int,
) -> list[dict[str, Any]]:
    """Score unlinked pairs that share friends; flag pairs with exactly one Promoter."""
    pairs = _two_hop_pairs(friends, focus)
    adamic_adar = {(u, v): score for u, v, score in nx.adamic_adar_index(friends, pairs)}
    jaccard = {(u, v): score for u, v, score in nx.jaccard_coefficient(friends, pairs)}
    allocation = {(u, v): score for u, v, score in nx.resource_allocation_index(friends, pairs)}
    rows = []
    for pair in pairs:
        others = [node for node in pair if node not in promoter_ids]
        rows.append(
            {
                "pair": list(pair),
                "adamic_adar": round(adamic_adar[pair], 4),
                "jaccard": round(jaccard[pair], 4),
                "resource_allocation": round(allocation[pair], 4),
                "common_friends": sorted(nx.common_neighbors(friends, *pair)),
                "referral_target": others[0] if len(others) == 1 else None,
            }
        )
    rows.sort(key=lambda row: (-row["adamic_adar"], -row["resource_allocation"], row["pair"]))
    return rows[:top_n]


def backbone_tree(friends: nx.Graph) -> nx.Graph:
    """The strongest-tie skeleton: a maximum spanning tree (a forest if disconnected)."""
    return nx.maximum_spanning_tree(friends, weight="weight")


def referral_tree(friends: nx.Graph, root: str, hops: int) -> dict[str, dict[str, Any]]:
    """Breadth-first tree from root up to `hops`; a node's parent is its strongest tie one hop closer."""
    depth = nx.single_source_shortest_path_length(friends, root, cutoff=hops)
    tree: dict[str, dict[str, Any]] = {root: {"hop": 0, "parent": None}}
    for node, hop in depth.items():
        if hop == 0:
            continue
        closer = [neighbor for neighbor in friends[node] if depth.get(neighbor) == hop - 1]
        parent = min(closer, key=lambda neighbor: (friends[node][neighbor]["distance"], neighbor))
        tree[node] = {"hop": hop, "parent": parent}
    return tree


def bill_split_hosts(
    card_rows: list[dict[str, Any]],
    payme_rows: list[dict[str, Any]],
    dining_categories: list[str],
    window: timedelta,
    min_friends: int,
) -> list[dict[str, Any]]:
    """Rank hosts of dining bills repaid over PayMe by min_friends+ people within window."""
    incoming: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for transfer in sorted(payme_rows, key=lambda row: row["timestamp"]):
        incoming[transfer["receiver_id"]].append(transfer)
    meals = sorted(
        (row for row in card_rows if row["mcc_category"] in dining_categories),
        key=lambda row: row["timestamp"],
    )
    used: set[str] = set()
    hosts: dict[str, dict[str, Any]] = {}
    for meal in meals:
        # Each transfer repays at most one meal, so back-to-back meals do not double count.
        end = meal["timestamp"] + window
        repaid = [
            transfer
            for transfer in incoming[meal["customer_id"]]
            if transfer["txn_id"] not in used and meal["timestamp"] <= transfer["timestamp"] <= end
        ]
        friends = {transfer["sender_id"] for transfer in repaid}
        if len(friends) < min_friends:
            continue
        used |= {transfer["txn_id"] for transfer in repaid}
        host = hosts.setdefault(meal["customer_id"], {"events": 0, "friends": set(), "repaid": 0.0})
        host["events"] += 1
        host["friends"] |= friends
        host["repaid"] += sum(transfer["amount"] for transfer in repaid)
        host["last_event"] = meal["timestamp"].date().isoformat()
    rows = [
        {
            "customer_id": cid,
            "events": host["events"],
            "distinct_friends": len(host["friends"]),
            "repaid_total": round(host["repaid"], 2),
            "last_event": host["last_event"],
        }
        for cid, host in hosts.items()
    ]
    return sorted(rows, key=lambda row: (-row["events"], -row["distinct_friends"], row["customer_id"]))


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


def _two_hop_pairs(friends: nx.Graph, focus: str | None) -> list[tuple[str, str]]:
    """Unlinked pairs with a friend in common: all pairs, or only those with focus."""
    pairs = set()
    for node in [focus] if focus else friends:
        for middle in friends[node]:
            for other in friends[middle]:
                if other != node and not friends.has_edge(node, other):
                    pairs.add((node, other) if focus else tuple(sorted((node, other))))
    return sorted(pairs)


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
