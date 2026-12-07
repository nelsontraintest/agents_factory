"""Scaffold a new agent folder, its evals, and a starter test from templates.

Run from the project root:
  .venv/bin/python scripts/new_agent.py recipe_helper
  .venv/bin/python scripts/new_agent.py recipe_helper --name "Recipe Helper" \
      --description "Suggests meals from what is in the fridge."

Existing files are never overwritten, so rerunning is safe.
"""

import argparse
from pathlib import Path
import sys

# Allow `python scripts/new_agent.py` to import the app package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent_scaffolder import AgentScaffolder
from app.config_loader import load_config


def main() -> None:
    """Parse the agent id and labels, scaffold its files, and print what happened."""
    args = _parse_args()
    config = load_config()
    scaffolder = AgentScaffolder(
        templates_folder=PROJECT_ROOT / config["scaffold"]["templates_folder"],
        target_root=PROJECT_ROOT,
        files=config["scaffold"]["files"],
    )

    # Default labels come from the id, e.g. recipe_helper -> "Recipe Helper".
    name = args.name or args.agent_id.replace("_", " ").title()
    description = args.description or f"Describe what {name} does in one sentence."
    try:
        result = scaffolder.scaffold(args.agent_id, name, description)
    except ValueError as error:
        sys.exit(f"Error: {error}")

    for path in result.created:
        print(f"created  {path.relative_to(PROJECT_ROOT)}")
    for path in result.skipped:
        print(f"skipped  {path.relative_to(PROJECT_ROOT)} (already exists)")
    print(
        "\nNext: edit agent.yaml and tools.py, run the new test with pytest, run\n"
        f"  .venv/bin/python scripts/eval_agent.py {args.agent_id}\n"
        "then click Reload in the Playground."
    )


def _parse_args() -> argparse.Namespace:
    """Read the new agent's id and optional display name and description."""
    parser = argparse.ArgumentParser(description="Scaffold a new agent from templates.")
    parser.add_argument("agent_id", help="snake_case folder name, e.g. recipe_helper")
    parser.add_argument("--name", help="Display name (default: from the agent id).")
    parser.add_argument("--description", help="One sentence for the Playground list.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
