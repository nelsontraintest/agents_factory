"""Credit-Card-first Friend-Zone knowledge graph and Promoter scoring."""

from collections import defaultdict
from pathlib import Path
import json
import math
import random
from typing import Any

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities


class PromoterKnowledgeGraph:
    """Build a banking Friend-Zone KG and rank likely Promoters."""

    def __init__(
        self,
        output_folder: Path,
        customer_count: int,
        merchant_count: int,
        random_seed: int,
        shared_merchant_min: int,
        centrality_weight: float,
        quality_weight: float,
        promoter_threshold: float,
    ) -> None:
        """Store graph settings and prepare the output folder."""
        self._output_folder = output_folder
        self._customer_count = customer_count
        self._merchant_count = merchant_count
        self._random_seed = random_seed
        self._shared_merchant_min = shared_merchant_min
        self._centrality_weight = centrality_weight
        self._quality_weight = quality_weight
        self._promoter_threshold = promoter_threshold
        self._output_folder.mkdir(parents=True, exist_ok=True)
        self._graph: nx.MultiDiGraph | None = None
        self._scores: dict[str, dict[str, Any]] = {}
        self._communities: list[dict[str, Any]] = []

    def refresh(self) -> dict[str, Any]:
        """Rebuild demo KG from synthetic CC + relationship data and rescore."""
        rng = random.Random(self._random_seed)
        raw = self._generate_demo_book(rng)
        self._graph = self._build_graph(raw)
        self._scores, self._communities = self._score_customers(
            self._graph, raw["customers"], rng
        )
        payload = self.export_dict()
        json_path = self._output_folder / "friend_zone_graph.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "customers": len(raw["customers"]),
            "merchants": len(raw["merchants"]),
            "cc_spend_edges": len(raw["spends"]),
            "friend_zone_edges": payload["stats"]["friend_zone_edges"],
            "promoters": payload["stats"]["promoter_count"],
            "communities": payload["stats"]["community_count"],
            "bridges": payload["stats"]["bridge_count"],
            "surveyed": payload["stats"]["surveyed_count"],
            "json_path": str(json_path),
        }

    def load_or_refresh(self) -> dict[str, Any]:
        """Load saved graph JSON if present; otherwise refresh from demo data."""
        json_path = self._output_folder / "friend_zone_graph.json"
        if json_path.exists():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            scores = list(payload.get("scores") or [])
            # Older demo files lack community/bridge/survey fields — rebuild them.
            if not scores or "community_id" not in scores[0]:
                return self.refresh()
            self._scores = {row["customer_id"]: row for row in scores}
            self._communities = list(payload.get("communities") or [])
            self._graph = self._graph_from_export(payload)
            return {"loaded_from": str(json_path), "stats": payload["stats"]}
        return self.refresh()

    def find_promoters(self, top_n: int, min_quality: float) -> list[dict[str, Any]]:
        """Return top likely Promoters filtered by minimum quality score."""
        self._ensure_ready()
        ranked = sorted(
            self._scores.values(),
            key=lambda row: row["promoter_score"],
            reverse=True,
        )
        filtered = [
            row
            for row in ranked
            if row["quality_score"] >= min_quality and row["is_promoter"]
        ]
        if not filtered:
            filtered = [row for row in ranked if row["quality_score"] >= min_quality]
        return filtered[:top_n]

    def explain_customer(self, customer_id: str) -> dict[str, Any] | None:
        """Explain one customer's promoter score and key Friend-Zone links."""
        self._ensure_ready()
        score = self._scores.get(customer_id)
        if score is None:
            return None
        assert self._graph is not None
        neighbors = []
        for _, neighbor, data in self._graph.out_edges(customer_id, data=True):
            if data.get("layer") != "friend_zone":
                continue
            neighbors.append(
                {
                    "neighbor_id": neighbor,
                    "neighbor_name": self._scores.get(neighbor, {}).get("name", neighbor),
                    "edge_type": data.get("edge_type"),
                    "weight": data.get("weight", 1.0),
                }
            )
        neighbors = sorted(neighbors, key=lambda item: item["weight"], reverse=True)[:8]
        return {
            "customer": score,
            "top_friend_zone_links": neighbors,
            "community": self._community_for(score.get("community_id")),
        }

    def list_communities(self) -> list[dict[str, Any]]:
        """Return Friend-Zone communities with size and promoter counts."""
        self._ensure_ready()
        return list(self._communities)

    def find_bridges(self, top_n: int) -> list[dict[str, Any]]:
        """Return customers who bridge communities (high betweenness / multi-community)."""
        self._ensure_ready()
        bridges = [row for row in self._scores.values() if row.get("is_bridge")]
        bridges = sorted(bridges, key=lambda row: row["bridge_score"], reverse=True)
        if not bridges:
            bridges = sorted(
                self._scores.values(),
                key=lambda row: row.get("bridge_score", 0.0),
                reverse=True,
            )
        return bridges[:top_n]

    def survey_overlap_report(self) -> dict[str, Any]:
        """Compare graph Promoter labels vs synthetic NPS survey labels."""
        self._ensure_ready()
        surveyed = [
            row for row in self._scores.values() if row.get("survey_label") is not None
        ]
        if not surveyed:
            return {
                "surveyed_count": 0,
                "precision": None,
                "recall": None,
                "f1": None,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": 0,
                "note": "No surveyed customers in the current demo book.",
            }

        tp = fp = fn = tn = 0
        for row in surveyed:
            graph_pos = bool(row["is_promoter"])
            survey_pos = row["survey_label"] == "promoter"
            if graph_pos and survey_pos:
                tp += 1
            elif graph_pos and not survey_pos:
                fp += 1
            elif (not graph_pos) and survey_pos:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall)
            else 0.0
        )
        return {
            "surveyed_count": len(surveyed),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "note": (
                "Demo survey labels are synthetic and biased toward high graph scores "
                "to illustrate validation, not real NPS outcomes."
            ),
        }

    def export_ego(
        self,
        customer_id: str,
        include_merchants: bool = True,
        merchant_limit: int = 8,
    ) -> dict[str, Any] | None:
        """Export a small ego-network payload for human inspection around one customer."""
        self._ensure_ready()
        assert self._graph is not None
        if customer_id not in self._scores:
            return None

        keep_nodes = {customer_id}
        for _, neighbor, data in self._graph.out_edges(customer_id, data=True):
            if data.get("layer") == "friend_zone":
                keep_nodes.add(neighbor)
        for source, _, data in self._graph.in_edges(customer_id, data=True):
            if data.get("layer") == "friend_zone":
                keep_nodes.add(source)

        if include_merchants:
            merchant_edges = [
                (target, data)
                for _, target, data in self._graph.out_edges(customer_id, data=True)
                if data.get("edge_type") == "SPENT_AT"
            ]
            merchant_edges = sorted(
                merchant_edges,
                key=lambda item: float(item[1].get("weight") or 0.0),
                reverse=True,
            )[:merchant_limit]
            for merchant_id, _ in merchant_edges:
                keep_nodes.add(merchant_id)

        nodes = []
        for node_id in keep_nodes:
            data = dict(self._graph.nodes[node_id])
            item = {"id": node_id, **data}
            if node_id in self._scores:
                item.update(
                    {
                        "promoter_score": self._scores[node_id]["promoter_score"],
                        "is_promoter": self._scores[node_id]["is_promoter"],
                        "community_id": self._scores[node_id].get("community_id"),
                        "is_bridge": self._scores[node_id].get("is_bridge"),
                        "survey_label": self._scores[node_id].get("survey_label"),
                    }
                )
            nodes.append(item)

        edges = []
        for source, target, data in self._graph.edges(data=True):
            if source not in keep_nodes or target not in keep_nodes:
                continue
            # Keep Friend-Zone links plus the focus customer's CC merchant spokes.
            if data.get("layer") == "friend_zone" or (
                source == customer_id and data.get("edge_type") == "SPENT_AT"
            ):
                edges.append({"source": source, "target": target, **data})

        focus = self._scores[customer_id]
        return {
            "focus_customer_id": customer_id,
            "focus": focus,
            "community": self._community_for(focus.get("community_id")),
            "nodes": nodes,
            "edges": edges,
            "scores": sorted(
                [self._scores[node_id] for node_id in keep_nodes if node_id in self._scores],
                key=lambda row: row["promoter_score"],
                reverse=True,
            ),
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "friend_zone_neighbors": max(0, len([n for n in nodes if n.get("node_type") == "Customer"]) - 1),
            },
            "schema": self.schema(),
            "communities": self._communities,
            "analysis_view": "ego",
        }

    def export_dict(self) -> dict[str, Any]:
        """Serialize nodes, edges, scores, and schema for saving/visualization."""
        self._ensure_ready()
        assert self._graph is not None
        nodes = []
        for node_id, data in self._graph.nodes(data=True):
            item = {"id": node_id, **data}
            if node_id in self._scores:
                item.update(
                    {
                        "promoter_score": self._scores[node_id]["promoter_score"],
                        "is_promoter": self._scores[node_id]["is_promoter"],
                        "community_id": self._scores[node_id].get("community_id"),
                        "is_bridge": self._scores[node_id].get("is_bridge"),
                        "survey_label": self._scores[node_id].get("survey_label"),
                    }
                )
            nodes.append(item)
        edges = []
        for source, target, data in self._graph.edges(data=True):
            edges.append({"source": source, "target": target, **data})
        schema = self.schema()
        promoter_count = sum(1 for row in self._scores.values() if row["is_promoter"])
        bridge_count = sum(1 for row in self._scores.values() if row.get("is_bridge"))
        surveyed_count = sum(
            1 for row in self._scores.values() if row.get("survey_label") is not None
        )
        friend_zone_edges = sum(1 for edge in edges if edge.get("layer") == "friend_zone")
        return {
            "schema": schema,
            "nodes": nodes,
            "edges": edges,
            "scores": sorted(
                self._scores.values(),
                key=lambda row: row["promoter_score"],
                reverse=True,
            ),
            "communities": self._communities,
            "survey_overlap": self.survey_overlap_report(),
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "friend_zone_edges": friend_zone_edges,
                "promoter_count": promoter_count,
                "community_count": len(self._communities),
                "bridge_count": bridge_count,
                "surveyed_count": surveyed_count,
            },
            "analysis_view": "full",
        }

    def schema(self) -> dict[str, Any]:
        """Describe Knowledge Graph node and edge types for analysts."""
        return {
            "nodes": [
                "Customer",
                "Merchant",
                "Card",
                "Household",
                "Channel",
            ],
            "edges": [
                {"type": "HAS_CARD", "from": "Customer", "to": "Card", "source": "card master"},
                {
                    "type": "SPENT_AT",
                    "from": "Customer",
                    "to": "Merchant",
                    "source": "credit card transactions",
                },
                {
                    "type": "SHARED_MERCHANT",
                    "from": "Customer",
                    "to": "Customer",
                    "source": "projected from CC co-spend",
                },
                {
                    "type": "SAME_HOUSEHOLD",
                    "from": "Customer",
                    "to": "Customer",
                    "source": "household linkage",
                },
                {
                    "type": "P2P_TRANSFER",
                    "from": "Customer",
                    "to": "Customer",
                    "source": "FPS / P2P payments",
                },
                {
                    "type": "USES_DIGITAL_CHANNEL",
                    "from": "Customer",
                    "to": "Channel",
                    "source": "digital footprint",
                },
                {
                    "type": "IN_HOUSEHOLD",
                    "from": "Customer",
                    "to": "Household",
                    "source": "household master",
                },
            ],
            "promoter_logic": (
                "Promoter score = centrality_weight * PageRank(Friend-Zone) + "
                "quality_weight * quality(transactions, spend, digital logins, products). "
                "Customers at/above promoter_threshold are labeled Promoter. "
                "Communities use greedy modularity on the undirected Friend-Zone graph. "
                "Bridges are high-betweenness customers spanning multiple communities. "
                "Validate graph labels against the surveyed NPS subset."
            ),
            "inspection_standard": (
                "Prefer leaderboard + ego-network + community/bridge views over full-graph plots."
            ),
        }

    def _ensure_ready(self) -> None:
        """Load or rebuild the graph if this instance has no scored network yet."""
        if self._graph is None or not self._scores:
            self.load_or_refresh()

    def _generate_demo_book(self, rng: random.Random) -> dict[str, Any]:
        """Create a stable synthetic retail-banking book for local demos."""
        first_names = [
            "Alex", "Bailey", "Chris", "Dana", "Evan", "Fran", "Gray", "Harper",
            "Ivan", "Jules", "Kai", "Logan", "Morgan", "Noah", "Owen", "Peyton",
        ]
        last_names = [
            "Chan", "Wong", "Lam", "Lee", "Cheung", "Ho", "Ng", "Tang",
            "Patel", "Singh", "Kim", "Park", "Tan", "Lim", "Garcia", "Silva",
        ]
        merchants = [
            {"merchant_id": f"M{i:03d}", "name": name, "category": category}
            for i, (name, category) in enumerate(
                [
                    ("CitySuper", "grocery"),
                    ("Starbucks HK", "cafe"),
                    ("Cathay Shop", "travel"),
                    ("Apple Store", "electronics"),
                    ("Wellcome", "grocery"),
                    ("Uniqlo", "apparel"),
                    ("Shell", "fuel"),
                    ("H&M", "apparel"),
                    ("IKEA", "home"),
                    ("ParknShop", "grocery"),
                    ("Adidas", "sport"),
                    ("Disney Store", "leisure"),
                    ("Uber", "transport"),
                    ("Deliveroo", "food"),
                    ("Mannings", "health"),
                    ("Watsons", "health"),
                    ("Sogo", "department"),
                    ("Lane Crawford", "luxury"),
                    ("Cinema City", "leisure"),
                    ("Pure Fitness", "sport"),
                    ("Octopus Topup", "transit"),
                    ("Hang Seng Mall", "retail"),
                    ("IKEA Food", "cafe"),
                    ("Asia Miles Shop", "travel"),
                ][: self._merchant_count],
                start=1,
            )
        ]
        customers = []
        for i in range(1, self._customer_count + 1):
            customers.append(
                {
                    "customer_id": f"C{i:04d}",
                    "name": f"{rng.choice(first_names)} {rng.choice(last_names)}",
                    "segment": rng.choice(["mass", "mass_affluent", "premier"]),
                    "product_count": rng.randint(1, 6),
                    "digital_logins_30d": rng.randint(0, 40),
                    "txn_count_90d": 0,
                    "spend_90d": 0.0,
                }
            )

        cards = []
        spends = []
        for customer in customers:
            card_id = f"CARD-{customer['customer_id']}"
            cards.append(
                {
                    "card_id": card_id,
                    "customer_id": customer["customer_id"],
                    "product": rng.choice(["Gold CC", "Red CC", "Visa Signature"]),
                }
            )
            # Hub customers spend across more merchants => higher Friend-Zone centrality.
            hub_bonus = 8 if customer["customer_id"] in {"C0003", "C0007", "C0012", "C0020"} else 0
            spend_n = rng.randint(4, 10) + hub_bonus
            chosen = rng.sample(merchants, k=min(spend_n, len(merchants)))
            for merchant in chosen:
                amount = round(rng.uniform(40, 1800), 2)
                spends.append(
                    {
                        "customer_id": customer["customer_id"],
                        "card_id": card_id,
                        "merchant_id": merchant["merchant_id"],
                        "amount": amount,
                    }
                )
                customer["txn_count_90d"] += 1
                customer["spend_90d"] += amount

        households = []
        household_links = []
        for h in range(1, 9):
            members = rng.sample(customers, k=2)
            hh_id = f"HH{h:03d}"
            households.append({"household_id": hh_id})
            for member in members:
                household_links.append(
                    {"customer_id": member["customer_id"], "household_id": hh_id}
                )
            household_links.append(
                {
                    "customer_id": members[0]["customer_id"],
                    "peer_id": members[1]["customer_id"],
                    "edge_type": "SAME_HOUSEHOLD",
                }
            )

        p2p_links = []
        for _ in range(18):
            a, b = rng.sample(customers, k=2)
            p2p_links.append(
                {
                    "customer_id": a["customer_id"],
                    "peer_id": b["customer_id"],
                    "edge_type": "P2P_TRANSFER",
                    "weight": round(rng.uniform(1, 5), 2),
                }
            )

        channels = [{"channel_id": "MOBILE_APP"}, {"channel_id": "INTERNET_BANKING"}]
        channel_links = []
        for customer in customers:
            if customer["digital_logins_30d"] >= 5:
                channel_links.append(
                    {
                        "customer_id": customer["customer_id"],
                        "channel_id": "MOBILE_APP",
                        "logins": customer["digital_logins_30d"],
                    }
                )
            if customer["digital_logins_30d"] >= 15:
                channel_links.append(
                    {
                        "customer_id": customer["customer_id"],
                        "channel_id": "INTERNET_BANKING",
                        "logins": customer["digital_logins_30d"] // 2,
                    }
                )

        return {
            "customers": customers,
            "merchants": merchants,
            "cards": cards,
            "spends": spends,
            "households": households,
            "household_links": household_links,
            "p2p_links": p2p_links,
            "channels": channels,
            "channel_links": channel_links,
        }

    def _build_graph(self, raw: dict[str, Any]) -> nx.MultiDiGraph:
        """Create a multi-relational KG including CC spends and Friend-Zone links."""
        graph = nx.MultiDiGraph()
        for customer in raw["customers"]:
            graph.add_node(
                customer["customer_id"],
                label=customer["name"],
                node_type="Customer",
                segment=customer["segment"],
            )
        for merchant in raw["merchants"]:
            graph.add_node(
                merchant["merchant_id"],
                label=merchant["name"],
                node_type="Merchant",
                category=merchant["category"],
            )
        for card in raw["cards"]:
            graph.add_node(card["card_id"], label=card["product"], node_type="Card")
            graph.add_edge(
                card["customer_id"],
                card["card_id"],
                edge_type="HAS_CARD",
                layer="product",
                weight=1.0,
            )
        for spend in raw["spends"]:
            graph.add_edge(
                spend["customer_id"],
                spend["merchant_id"],
                edge_type="SPENT_AT",
                layer="credit_card",
                weight=float(spend["amount"]),
                card_id=spend["card_id"],
            )
        for household in raw["households"]:
            graph.add_node(
                household["household_id"],
                label=household["household_id"],
                node_type="Household",
            )
        for link in raw["household_links"]:
            if "household_id" in link:
                graph.add_edge(
                    link["customer_id"],
                    link["household_id"],
                    edge_type="IN_HOUSEHOLD",
                    layer="household",
                    weight=1.0,
                )
            elif link.get("edge_type") == "SAME_HOUSEHOLD":
                graph.add_edge(
                    link["customer_id"],
                    link["peer_id"],
                    edge_type="SAME_HOUSEHOLD",
                    layer="friend_zone",
                    weight=3.0,
                )
        for link in raw["p2p_links"]:
            graph.add_edge(
                link["customer_id"],
                link["peer_id"],
                edge_type="P2P_TRANSFER",
                layer="friend_zone",
                weight=float(link["weight"]),
            )
        for channel in raw["channels"]:
            graph.add_node(
                channel["channel_id"],
                label=channel["channel_id"],
                node_type="Channel",
            )
        for link in raw["channel_links"]:
            graph.add_edge(
                link["customer_id"],
                link["channel_id"],
                edge_type="USES_DIGITAL_CHANNEL",
                layer="digital",
                weight=float(link["logins"]),
            )
        self._add_shared_merchant_edges(graph)
        return graph

    def _add_shared_merchant_edges(self, graph: nx.MultiDiGraph) -> None:
        """Project CC co-spend into customer–customer SHARED_MERCHANT Friend-Zone edges."""
        merchants_by_customer: dict[str, set[str]] = defaultdict(set)
        for source, target, data in graph.edges(data=True):
            if data.get("edge_type") != "SPENT_AT":
                continue
            merchants_by_customer[source].add(target)

        customer_ids = sorted(merchants_by_customer)
        for i, left in enumerate(customer_ids):
            for right in customer_ids[i + 1 :]:
                shared = merchants_by_customer[left] & merchants_by_customer[right]
                if len(shared) < self._shared_merchant_min:
                    continue
                weight = float(len(shared))
                graph.add_edge(
                    left,
                    right,
                    edge_type="SHARED_MERCHANT",
                    layer="friend_zone",
                    weight=weight,
                    shared_merchants=len(shared),
                )
                graph.add_edge(
                    right,
                    left,
                    edge_type="SHARED_MERCHANT",
                    layer="friend_zone",
                    weight=weight,
                    shared_merchants=len(shared),
                )

    def _score_customers(
        self,
        graph: nx.MultiDiGraph,
        customers: list[dict[str, Any]],
        rng: random.Random,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Score promoters, detect communities/bridges, and attach demo survey labels."""
        friend = self._friend_zone_digraph(graph, customers)
        undirected = friend.to_undirected()
        pagerank = (
            self._weighted_pagerank(friend)
            if friend.number_of_edges()
            else {customer["customer_id"]: 0.0 for customer in customers}
        )
        quality_raw = {
            customer["customer_id"]: self._quality_value(customer) for customer in customers
        }
        pr_norm = self._normalize({cid: pagerank.get(cid, 0.0) for cid in quality_raw})
        q_norm = self._normalize(quality_raw)
        community_of, communities = self._detect_communities(undirected, customers)
        bridge_raw = self._bridge_raw_scores(undirected, community_of)
        bridge_norm = self._normalize(bridge_raw)

        scores: dict[str, dict[str, Any]] = {}
        for customer in customers:
            cid = customer["customer_id"]
            centrality = pr_norm[cid]
            quality = q_norm[cid]
            promoter_score = (
                self._centrality_weight * centrality + self._quality_weight * quality
            )
            bridge_score = bridge_norm.get(cid, 0.0)
            scores[cid] = {
                "customer_id": cid,
                "name": customer["name"],
                "segment": customer["segment"],
                "centrality_score": round(centrality, 4),
                "quality_score": round(quality, 4),
                "promoter_score": round(promoter_score, 4),
                "is_promoter": promoter_score >= self._promoter_threshold,
                "txn_count_90d": customer["txn_count_90d"],
                "spend_90d": round(customer["spend_90d"], 2),
                "digital_logins_30d": customer["digital_logins_30d"],
                "product_count": customer["product_count"],
                "friend_zone_degree": int(friend.degree(cid)) if cid in friend else 0,
                "community_id": community_of.get(cid),
                "bridge_score": round(bridge_score, 4),
                "is_bridge": False,
                "survey_label": None,
            }

        self._flag_bridges(scores, bridge_norm)
        self._attach_survey_labels(scores, rng)
        community_rows = self._summarize_communities(communities, scores)
        return scores, community_rows

    def _friend_zone_digraph(
        self,
        graph: nx.MultiDiGraph,
        customers: list[dict[str, Any]],
    ) -> nx.DiGraph:
        """Project Friend-Zone edges into a weighted customer digraph."""
        friend = nx.DiGraph()
        for source, target, data in graph.edges(data=True):
            if data.get("layer") != "friend_zone":
                continue
            weight = float(data.get("weight") or 1.0)
            if friend.has_edge(source, target):
                friend[source][target]["weight"] += weight
            else:
                friend.add_edge(source, target, weight=weight)
        for customer in customers:
            friend.add_node(customer["customer_id"])
        return friend

    def _detect_communities(
        self,
        undirected: nx.Graph,
        customers: list[dict[str, Any]],
    ) -> tuple[dict[str, str], list[set[str]]]:
        """Detect Friend-Zone communities with greedy modularity."""
        if undirected.number_of_edges() == 0:
            community_of = {
                customer["customer_id"]: f"COMM-{index:03d}"
                for index, customer in enumerate(customers, start=1)
            }
            return community_of, [{cid} for cid in community_of]

        communities = list(
            greedy_modularity_communities(undirected, weight="weight")
        )
        community_of: dict[str, str] = {}
        for index, members in enumerate(communities, start=1):
            community_id = f"COMM-{index:03d}"
            for member in members:
                community_of[str(member)] = community_id
        for customer in customers:
            community_of.setdefault(
                customer["customer_id"], f"COMM-{len(communities) + 1:03d}"
            )
        return community_of, [set(map(str, members)) for members in communities]

    def _bridge_raw_scores(
        self,
        undirected: nx.Graph,
        community_of: dict[str, str],
    ) -> dict[str, float]:
        """Score bridge potential via betweenness and multi-community neighbors."""
        if undirected.number_of_edges() == 0:
            return {node: 0.0 for node in undirected.nodes()}
        betweenness = nx.betweenness_centrality(undirected, weight="weight")
        raw: dict[str, float] = {}
        for node in undirected.nodes():
            neighbor_communities = {
                community_of.get(str(neighbor))
                for neighbor in undirected.neighbors(node)
                if community_of.get(str(neighbor))
            }
            raw[str(node)] = float(betweenness.get(node, 0.0)) + 0.35 * max(
                0, len(neighbor_communities) - 1
            )
        return raw

    def _flag_bridges(
        self,
        scores: dict[str, dict[str, Any]],
        bridge_norm: dict[str, float],
    ) -> None:
        """Mark the top bridge quartile as bridge customers."""
        if not bridge_norm:
            return
        ranked = sorted(bridge_norm.values(), reverse=True)
        cutoff_index = max(0, len(ranked) // 4 - 1)
        cutoff = ranked[cutoff_index] if ranked else 1.0
        for cid, row in scores.items():
            row["is_bridge"] = bridge_norm.get(cid, 0.0) >= cutoff and bridge_norm.get(cid, 0.0) > 0

    def _attach_survey_labels(
        self,
        scores: dict[str, dict[str, Any]],
        rng: random.Random,
    ) -> None:
        """Attach a partial synthetic NPS survey so overlap metrics can be demoed."""
        ranked = sorted(
            scores.values(), key=lambda row: row["promoter_score"], reverse=True
        )
        # Always survey top graph promoters plus a random mass-market sample.
        must_survey = {row["customer_id"] for row in ranked[:6]}
        remaining = [cid for cid in scores if cid not in must_survey]
        extra_n = max(6, len(scores) // 4)
        surveyed = must_survey | set(rng.sample(remaining, k=min(extra_n, len(remaining))))
        for cid in surveyed:
            graph_promoter = scores[cid]["is_promoter"]
            # Bias survey Promoters toward graph Promoters, with limited noise.
            if graph_promoter:
                label = "promoter" if rng.random() < 0.88 else "passive"
            else:
                label = "promoter" if rng.random() < 0.12 else rng.choice(["passive", "detractor"])
            scores[cid]["survey_label"] = label

    def _summarize_communities(
        self,
        communities: list[set[str]],
        scores: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build analyst-friendly community summary rows."""
        rows: list[dict[str, Any]] = []
        for index, members in enumerate(communities, start=1):
            community_id = f"COMM-{index:03d}"
            member_scores = [scores[cid] for cid in members if cid in scores]
            promoters = [row for row in member_scores if row["is_promoter"]]
            top = sorted(
                member_scores, key=lambda row: row["promoter_score"], reverse=True
            )[:3]
            rows.append(
                {
                    "community_id": community_id,
                    "size": len(member_scores),
                    "promoter_count": len(promoters),
                    "avg_promoter_score": round(
                        (
                            sum(row["promoter_score"] for row in member_scores)
                            / len(member_scores)
                        )
                        if member_scores
                        else 0.0,
                        4,
                    ),
                    "top_members": [
                        {
                            "customer_id": row["customer_id"],
                            "name": row["name"],
                            "promoter_score": row["promoter_score"],
                        }
                        for row in top
                    ],
                }
            )
        return sorted(rows, key=lambda row: row["promoter_count"], reverse=True)

    def _community_for(self, community_id: str | None) -> dict[str, Any] | None:
        """Find one community summary by ID."""
        if not community_id:
            return None
        for row in self._communities:
            if row["community_id"] == community_id:
                return row
        return None

    def _quality_value(self, customer: dict[str, Any]) -> float:
        """Compress banking activity signals into one raw quality value."""
        return (
            0.35 * math.log1p(customer["txn_count_90d"])
            + 0.35 * math.log1p(customer["spend_90d"])
            + 0.20 * math.log1p(customer["digital_logins_30d"])
            + 0.10 * customer["product_count"]
        )

    def _normalize(self, values: dict[str, float]) -> dict[str, float]:
        """Min-max normalize a numeric map into 0..1 scores."""
        if not values:
            return {}
        lo = min(values.values())
        hi = max(values.values())
        if hi <= lo:
            return {key: 0.0 for key in values}
        return {key: (value - lo) / (hi - lo) for key, value in values.items()}

    def _weighted_pagerank(
        self,
        graph: nx.DiGraph,
        damping: float = 0.85,
        max_iter: int = 50,
        tol: float = 1e-6,
    ) -> dict[str, float]:
        """Compute a simple weighted PageRank without NumPy/SciPy backends."""
        nodes = list(graph.nodes())
        if not nodes:
            return {}
        n = len(nodes)
        rank = {node: 1.0 / n for node in nodes}
        out_weight = {
            node: sum(data.get("weight", 1.0) for _, _, data in graph.out_edges(node, data=True))
            for node in nodes
        }

        for _ in range(max_iter):
            new_rank = {node: (1.0 - damping) / n for node in nodes}
            dangling_sum = sum(rank[node] for node in nodes if out_weight[node] == 0.0)
            for node in nodes:
                new_rank[node] += damping * dangling_sum / n
            for source, target, data in graph.edges(data=True):
                weight = float(data.get("weight", 1.0))
                if out_weight[source] <= 0:
                    continue
                new_rank[target] += damping * rank[source] * (weight / out_weight[source])
            diff = sum(abs(new_rank[node] - rank[node]) for node in nodes)
            rank = new_rank
            if diff < tol:
                break
        return rank

    def _graph_from_export(self, payload: dict[str, Any]) -> nx.MultiDiGraph:
        """Rebuild a NetworkX graph from exported JSON nodes/edges."""
        graph = nx.MultiDiGraph()
        for node in payload["nodes"]:
            node_id = node["id"]
            attrs = {key: value for key, value in node.items() if key != "id"}
            graph.add_node(node_id, **attrs)
        for edge in payload["edges"]:
            attrs = {
                key: value
                for key, value in edge.items()
                if key not in {"source", "target"}
            }
            graph.add_edge(edge["source"], edge["target"], **attrs)
        return graph
