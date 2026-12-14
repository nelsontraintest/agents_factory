# Banyan Research Librarian

## Goal
A local research agent that keeps a personal library of **Under the Banyan Tree**
(HSBC Global Investment Research) YouTube episodes, then answers Asia economics /
markets questions by retrieving what Fred, Herald, and guests actually said—with
episode citations. Built for personal study and idea checking, not redistribution
of full transcripts.

## Tools
1. `sync_new_episodes(max_new)` — Scan the YouTube playlist, download English
   auto-captions for new episodes, chunk them, and save into the local SQLite library.
2. `search_banyan_library(query, limit)` — Full-text search across transcript chunks;
   returns short quotes plus episode title, date, and YouTube URL.
3. `get_episode(video_id)` — Load one episode's metadata and a short transcript preview.
4. `library_stats()` — Show how many episodes/chunks are indexed and when the last sync ran.

## Storage & Memory
- Local data: `output/banyan_tree.db` (SQLite episodes + chunks + FTS5 index)
- Agent settings: `agents/banyan_research/config.yaml` (playlist URL, chunk size, sync defaults)
- Cross-session memory (`builtin_tools: [memory]`): on — remember user focus areas
  (e.g. India, AI hardware, rates) to prefer those topics when searching

## Example Prompts
- "Sync the latest Banyan Tree episodes into my library."
- "What have they said recently about data centres or AI hardware in Asia?"
- "Summarise the India diversification discussion and cite the episode."

## Stretch Ideas
- Scheduled daily sync via `python scripts/sync_banyan.py`
- Local embeddings for semantic search when FTS5 is not enough
- Rich cards with episode thumbnails and deep links into YouTube
