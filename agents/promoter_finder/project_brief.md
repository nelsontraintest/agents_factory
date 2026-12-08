# Promoter Finder (Knowledge Graph)

## Goal
Help a retail-banking analyst find likely **Promoters** (customers likely to recommend
HSBC) beyond the few who answer NPS surveys. The analyst uploads their own PayMe and
credit-card data, the agent builds a **Friend-Zone** graph from it, and several graph
views (centralities, communities, predicted ties, trees, bill-split hosts, layer
comparison) let the analyst pick favourite customers and save a shortlist for action.
Everything runs locally on Ollama.

## Input data (Upload button, kept per agent across chats)
Defined once in `config.yaml` (`datasets:`); `describe_input_format` shows it and saves
template CSVs. Pseudonymized IDs only.
- `customers.csv` (required): customer_id, segment, product_count, digital_logins_30d,
  optional tenure_months.
- `payme_transfers.csv`: txn_id, sender_id, receiver_id, amount, timestamp. IDs not in
  customers.csv become External (non-HSBC) nodes.
- `card_transactions.csv`: txn_id, customer_id, merchant_id, mcc_category, amount,
  timestamp, optional merchant_name.
- `households.csv` (optional): customer_id, household_id.
- `survey.csv` (optional): customer_id, nps_score. Used only for validation.
At least one of PayMe or card data is required. Without uploads, tools use the
committed sample data in `sample_data/` (rewrite it with `make_sample_data.py`).

## Graph
- Nodes: Customer, External, Merchant.
- Friend-zone edges: `PAYME_TRANSFER` (weight = transfers between the pair),
  `SHARED_MERCHANT` (customers sharing 2+ merchants), `SAME_HOUSEHOLD`.
- Credit-card edges: `SPENT_AT`.
- Path measures use distance = 1 / weight, so strong ties are short.
- Promoter score = 0.6 x weighted PageRank + 0.4 x quality (card activity, digital
  logins, products); 0.62 or more is labelled Promoter.

## Tools
1. `describe_input_format(dataset)`: files, columns, templates, where to upload.
2. `build_graph(source)`: validate and build from uploads or sample data.
3. `find_promoters(top_n, min_quality)`: the leaderboard.
4. `explain_customer_promoter_score(customer_id)`: score parts, ties, community, reach.
5. `compare_centralities(top_n)`: seven measures and where they agree.
6. `detect_communities(method)`: circles, untapped circles, bridges.
7. `predict_relationships(customer_id, top_n)`: likely missing ties, referral targets.
8. `build_tree(kind, customer_id, hops)`: strongest-tie backbone or referral reach.
9. `find_bill_split_hosts(window_hours, top_n)`: who hosts group meals.
10. `compare_layers(top_n)`: card-only vs PayMe-only vs combined rankings.
11. `validate_promoters_against_survey()`: precision and recall against survey.csv.
12. `inspect_promoter_graph(focus_customer_id, view)`: ego or full graph view.
13. `save_shortlist(name, customer_ids, reason)`: save picked customers, CSV download.
14. `list_shortlists()`: saved shortlists.

## Storage & Memory
- Uploads: `output/uploads/promoter_finder/` (shared by all chats).
- Built graph: `output/promoter_finder/graph.json` (data, not served).
- Graph views and templates: chat artifacts, shown in the Artifacts tab.
- Shortlists: `output/promoter_finder.db` (SQLite).
- Cross-session memory: on, for analyst preferences such as a focus segment.

## Example Prompts
- "What data should I upload?"
- "I uploaded my files. Build the graph."
- "Show the friend circles and any circle with no Promoter."
- "Save C0033 and C0017 as a shortlist called dinner hosts for the referral pilot."
