"""CLI entry point to sync Under the Banyan Tree episodes on a schedule.

Run from the project root:
  .venv/bin/python scripts/sync_banyan.py
  .venv/bin/python scripts/sync_banyan.py --max-new 12
"""

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/sync_banyan.py` to import the app package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.banyan_research.tools import library_stats, sync_new_episodes


def main() -> None:
    """Parse CLI flags, run a sync, and print a JSON summary."""
    parser = argparse.ArgumentParser(
        description="Sync new Under the Banyan Tree YouTube episodes into SQLite."
    )
    parser.add_argument(
        "--max-new",
        type=int,
        default=8,
        help="Maximum number of new episodes to ingest this run.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Print library stats without syncing.",
    )
    args = parser.parse_args()

    if args.stats_only:
        print(json.dumps(library_stats(), indent=2))
        return

    result = sync_new_episodes(max_new=args.max_new)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
