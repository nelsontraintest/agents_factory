# Promoter Finder (Knowledge Graph)

## Goal
Help a retail-banking analyst find likely **Promoters** (customers likely to recommend
HSBC) beyond the few who answer NPS surveys. The analyst uploads their own PayMe,
credit-card, and coarse geo location data, the agent builds a **Friend-Zone** graph from
it, and several graph views (centralities, communities, predicted ties, trees,
bill-split hosts, layer comparison) let the analyst pick favourite customers and save a
shortlist for action. Everything runs locally on Ollama.

## How to use it
1. Start the Playground (`python main.py`), open it in the browser, and pick
   **Promoter Finder**.
2. Ask **"What data should I upload?"** The agent lists the files and columns and
   saves template CSVs in the Artifacts tab.
3. Click **Upload** next to the chat box and send your CSVs (pseudonymized IDs only).
   Files stay under `output/uploads/promoter_finder/` for every later chat. Until you
   upload a `customers.csv`, the agent uses the sample data in `sample_data/`.
4. Say **"I uploaded my files. Build the graph."** If the files have errors, the agent
   lists them with row numbers and does not build. Fix, re-upload, and ask again.
5. Ask analysis questions in plain words. Useful ones:
   - "Who are the top 10 likely Promoters?"
   - "Why does C0017 score high?"
   - "Which customers are central on every measure?"
   - "Show the friend circles and any circle with no Promoter."
   - "Who hosts group meals that friends pay back over PayMe?"
   - "How much do the card-only, PayMe-only, and geo top 10 lists overlap?"
   - "Predicted ties for C0007."
   - "Referral tree from C0017."
   Each answer includes a table. Most also save a coloured graph view; open it from
   the Artifacts tab.
6. When you have favourites, ask to save them, for example
   **"Save C0017 and C0009 as a shortlist called dinner-hosts for the referral pilot."**
   The agent stores them and gives a CSV in Artifacts for a campaign.

## Input data (Upload button, kept per agent across chats)
Defined once in `config.yaml` (`datasets:`); `describe_input_format` shows it and saves
template CSVs. Pseudonymized IDs only.
- `customers.csv` (required): customer_id, segment, product_count, digital_logins_30d,
  optional tenure_months.
- `payme_transfers.csv`: txn_id, sender_id, receiver_id, amount, timestamp. IDs not in
  customers.csv become External (non-HSBC) nodes.
- `card_transactions.csv`: txn_id, customer_id, merchant_id, mcc_category, amount,
  timestamp, optional merchant_name.
- `customer_locations.csv` (optional): customer_id, district_id, optional building_id,
  lat, lon. Coarse area codes only (no street addresses).
- `merchant_locations.csv` (optional): merchant_id, district_id, optional lat, lon.
- `survey.csv` (optional): customer_id, nps_score. Used only for validation.
At least one of PayMe or card data is required. Without uploads, tools use the
committed sample data in `sample_data/` (rewrite it with `make_sample_data.py`).

## Graph
- Nodes: Customer, External, Merchant.
- Friend-zone edges: `PAYME_TRANSFER` (weight = transfers between the pair),
  `SHARED_MERCHANT` (customers sharing 2+ merchants), `SAME_DISTRICT` (customers in the
  same small district; large districts are skipped), `SHARED_AREA` (customers who spend
  in the same merchant districts).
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
10. `compare_layers(top_n)`: card vs PayMe vs geo vs combined rankings.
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
