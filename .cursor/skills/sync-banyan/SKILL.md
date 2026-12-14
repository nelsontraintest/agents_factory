---
name: sync-banyan
description: Sync Under the Banyan Tree YouTube captions into the local SQLite research library. Use when the user asks to update, refresh, or ingest Banyan Tree / HSBC podcast episodes.
---

# Sync Banyan Tree Library

Keep `output/banyan_tree.db` up to date with the YouTube playlist configured in
`agents/banyan_research/config.yaml`.

## Workflow

1. Run from the project root:
   ```bash
   .venv/bin/python scripts/sync_banyan.py --max-new 8
   ```
2. For a status check only:
   ```bash
   .venv/bin/python scripts/sync_banyan.py --stats-only
   ```
3. Report `added_count`, any `errors`, and total `episode_count` / `chunk_count`.
4. Remind the user they can also say “Sync the latest episodes” inside the
   Playground to the **Banyan Research Librarian** agent.

## Notes
- Requires `yt-dlp` on PATH and network access.
- Captions are YouTube auto-captions; treat quotes as approximate.
- Do not republish full transcripts outside this local library.
