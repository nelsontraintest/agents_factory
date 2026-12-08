"""Tests for Promoter Finder graph metrics on small hand-made Friend-Zone graphs."""

import networkx as nx
import pytest

from agents.promoter_finder.promoter_kg import friend_digraph, friend_graph
from agents.promoter_finder.promoter_metrics import (
    CENTRALITIES,
    COMMUNITY_METHODS,
    community_labels,
    find_bridges,
    find_communities,
    modularity,
    rank_centralities,
    weighted_pagerank,
)


def _people_graph(edges: list[tuple[str, str, float]], edge_type: str = "SHARED_MERCHANT") -> nx.MultiDiGraph:
    """Build a knowledge graph of Customer nodes joined by friend-zone edges."""
    graph = nx.MultiDiGraph()
    for left, right, weight in edges:
        for node in (left, right):
            graph.add_node(node, node_type="Customer")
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
