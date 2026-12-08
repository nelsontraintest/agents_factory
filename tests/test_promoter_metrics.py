"""Tests for Promoter Finder graph metrics on small hand-made Friend-Zone graphs."""

from datetime import datetime, timedelta

import networkx as nx
import pytest

from agents.promoter_finder.promoter_kg import friend_digraph, friend_graph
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
    weighted_pagerank,
)


def _people_graph(edges: list[tuple[str, str, float]], edge_type: str = "SHARED_MERCHANT") -> nx.MultiDiGraph:
    """Build a knowledge graph of Customer nodes joined by friend-zone edges."""
    graph = nx.MultiDiGraph()
    for left, right, weight in edges:
        for node in (left, right):
            node_type = "External" if node.startswith("X") else "Customer"
            graph.add_node(node, node_type=node_type)
        graph.add_edge(left, right, edge_type=edge_type, layer="friend_zone", weight=weight)
    return graph


def _two_cliques() -> nx.MultiDiGraph:
    """Two 4-person cliques, A1-A4 and B1-B4, joined only by the edge A1-B1."""
    edges = []
    for side in "AB":
        members = [f"{side}{index}" for index in range(1, 5)]
        edges += [(left, right, 1.0) for i, left in enumerate(members) for right in members[i + 1 :]]
    return _people_graph(edges + [("A1", "B1", 1.0)])


def test_star_center_ranks_first_on_every_centrality() -> None:
    """The hub of a star is rank 1 on all seven measures, so it is in every top 1."""
    graph = _people_graph([("HUB", f"L{index}", 1.0) for index in range(1, 5)])
    friends = friend_graph(graph)
    pagerank = weighted_pagerank(friend_digraph(graph))

    rows = rank_centralities(friends, pagerank, sorted(friends), top_n=1)

    assert rows[0]["customer_id"] == "HUB"
    assert [rows[0][name] for name in CENTRALITIES] == [1] * 7
    assert rows[0]["times_in_top_n"] == 7


@pytest.mark.parametrize("method", list(COMMUNITY_METHODS))
def test_two_cliques_split_into_two_communities(method: str) -> None:
    """Every method finds the two cliques as the two communities."""
    friends = friend_graph(_two_cliques())

    communities = find_communities(friends, method, seed=42)

    assert sorted(sorted(group) for group in communities) == [
        ["A1", "A2", "A3", "A4"],
        ["B1", "B2", "B3", "B4"],
    ]
    assert modularity(friends, communities) > 0.3


def test_nodes_joining_two_cliques_are_the_bridges() -> None:
    """Only A1 and B1 touch both communities, and they carry all cross paths."""
    friends = friend_graph(_two_cliques())
    community_of = community_labels(find_communities(friends, "louvain", seed=42))

    bridges = find_bridges(friends, community_of, set(friends), top_n=5)

    assert [row["customer_id"] for row in bridges] == ["A1", "B1"]
    assert [row["communities_touched"] for row in bridges] == [2, 2]
    # A1 is on the path of all 12 cross pairs (A2-A4 x B1-B4) of the 21 pairs of other nodes.
    assert bridges[0]["betweenness"] == pytest.approx(12 / 21, abs=1e-4)


def test_link_prediction_ranks_the_pair_with_two_exclusive_friends_first() -> None:
    """C and D share A and B (degree 2 each), so they beat A-B, who share C (degree 3) and D."""
    friends = friend_graph(_people_graph([("A", "C", 1), ("A", "D", 1), ("B", "C", 1), ("B", "D", 1), ("E", "C", 1)]))

    pairs = predict_links(friends, None, promoter_ids={"C"}, top_n=10)

    assert [row["pair"] for row in pairs] == [["C", "D"], ["A", "B"], ["A", "E"], ["B", "E"]]
    top = pairs[0]
    assert top["common_friends"] == ["A", "B"]
    assert (top["jaccard"], top["resource_allocation"]) == (pytest.approx(2 / 3, abs=1e-4), 1.0)
    assert top["referral_target"] == "D"
    assert pairs[1]["referral_target"] is None
    assert [row["pair"] for row in predict_links(friends, "E", set(), 10)] == [["E", "A"], ["E", "B"]]


def test_backbone_keeps_the_strongest_ties_without_cycles() -> None:
    """On a 4-node graph the maximum spanning tree keeps A-B 5, C-D 4, A-C 3."""
    friends = friend_graph(
        _people_graph([("A", "B", 5), ("B", "C", 1), ("C", "D", 4), ("A", "C", 3), ("B", "D", 2)])
    )

    tree = backbone_tree(friends)

    assert {tuple(sorted(edge)) for edge in tree.edges()} == {("A", "B"), ("C", "D"), ("A", "C")}


def test_referral_tree_counts_reach_per_hop_along_strongest_ties() -> None:
    """R reaches A and X1 in one hop, B and X2 in two; C at three hops is cut off."""
    friends = friend_graph(
        _people_graph(
            [("R", "A", 1), ("R", "D", 1), ("R", "X1", 1), ("A", "B", 1), ("D", "B", 5), ("A", "X2", 1), ("B", "C", 1)]
        )
    )

    tree = referral_tree(friends, "R", hops=2)

    assert {node: info["hop"] for node, info in tree.items()} == {
        "R": 0, "A": 1, "D": 1, "X1": 1, "B": 2, "X2": 2,
    }
    assert tree["B"]["parent"] == "D"  # weight 5 to D beats weight 1 to A
    assert tree["X2"]["parent"] == "A"


def test_bill_split_needs_two_friends_inside_the_window() -> None:
    """A 19:00 dinner repaid by F1 and F2 within 6 hours counts; F3 at +8h does not."""
    dinner = datetime(2026, 9, 5, 19, 0)
    card = [{"txn_id": "T1", "customer_id": "H", "mcc_category": "restaurant", "amount": 900.0, "timestamp": dinner}]
    payme = [
        {"txn_id": "P1", "sender_id": "F1", "receiver_id": "H", "amount": 300.0, "timestamp": dinner + timedelta(hours=1)},
        {"txn_id": "P2", "sender_id": "F2", "receiver_id": "H", "amount": 300.0, "timestamp": dinner + timedelta(hours=5)},
        {"txn_id": "P3", "sender_id": "F3", "receiver_id": "H", "amount": 300.0, "timestamp": dinner + timedelta(hours=8)},
    ]

    six_hours = bill_split_hosts(card, payme, ["restaurant"], timedelta(hours=6), min_friends=2)
    two_hours = bill_split_hosts(card, payme, ["restaurant"], timedelta(hours=2), min_friends=2)

    assert six_hours == [
        {"customer_id": "H", "events": 1, "distinct_friends": 2, "repaid_total": 600.0, "last_event": "2026-09-05"}
    ]
    assert two_hours == []
