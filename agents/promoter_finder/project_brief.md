# Promoter Finder (Knowledge Graph)

## Goal
Help retail banking analysts find likely **Promoters** (customers likely to recommend
HSBC) without relying only on limited NPS survey responses. Build a local Knowledge
Graph mainly from **Credit Card transactions**, plus household, P2P, and digital
footprint signals. Rank customers by network centrality × customer quality, and let
users **inspect an interactive graph**.

## Tools
1. `refresh_promoter_graph()` — Rebuild the KG from demo banking data (CC spends + other links).
2. `find_promoters(top_n, min_quality)` — Rank likely Promoters with scores and reasons.
3. `explain_customer_promoter_score(customer_id)` — Break down centrality, quality, community, bridges.
4. `list_friend_zone_communities()` — Show modularity communities and promoter density.
5. `find_bridge_customers(top_n)` — Rank customers who connect multiple communities.
6. `validate_promoters_against_survey()` — Precision/recall vs surveyed NPS subset.
7. `inspect_promoter_graph(focus_customer_id, view)` — Default **ego** inspector (not full hairball).
8. `describe_graph_schema()` — Explain node/edge types used in the Friend-Zone KG.

## Graph design (must include Credit Card)
- Nodes: `Customer`, `Merchant`, `Card`, `Household`, `Channel`
- CC edges: `HAS_CARD`, `SPENT_AT` (customer→merchant via card spend)
- Friend-Zone edges: projected `SHARED_MERCHANT` customer–customer links, plus
  `SAME_HOUSEHOLD`, `P2P_TRANSFER`, `USES_DIGITAL_CHANNEL`
- Promoter score: PageRank centrality on the customer Friend-Zone graph ×
  quality (transactions, spend, digital logins, product holdings)

## Storage & Memory
- Local data: `output/artifacts/promoter_finder/` (graph JSON + interactive HTML)
- Cross-session memory: `true` — remember analyst focus segments (e.g. mass affluent)

## Example Prompts
- "Refresh the promoter knowledge graph from credit card data."
- "Who are the top 10 likely Promoters and why?"
- "Open the graph and focus on customer C0007 so I can inspect their Friend Zone."
