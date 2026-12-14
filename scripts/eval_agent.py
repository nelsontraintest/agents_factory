"""Run agents' evals.yaml cases against local Ollama and save a JSON report per agent.

Run from the project root:
  .venv/bin/python scripts/eval_agent.py weather_helper
  .venv/bin/python scripts/eval_agent.py --all --model qwen3.8:latest

Every run uses a throwaway database, artifacts, uploads, and sandbox folder, so
output/factory.db is never touched. Exits with code 1 if any case fails.
"""

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

# Allow `python scripts/eval_agent.py` to import the app package and main.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config_loader import load_config
from app.evaluator import AgentEvaluator, EvalResult, load_eval_suite
from app.models import FactoryServices
from main import build_services


def main() -> None:
    """Run the chosen agents' evals, print a table per agent, and set the exit code."""
    args = _parse_args()
    config = load_config()
    agent_ids = [args.agent_id] if args.agent_id else _agents_with_evals(config)

    # Step 1: Wire the real engine to throwaway storage so real chats stay untouched.
    all_results: list[EvalResult] = []
    with tempfile.TemporaryDirectory(prefix="agent-evals-") as temp_folder:
        services = build_services(_with_temp_storage(config, Path(temp_folder)))

        # Step 2: Run each agent's cases and save its report as soon as it finishes.
        for agent_id in agent_ids:
            all_results += _evaluate_agent(agent_id, services, config, args.model)

    passed_count = sum(result.passed for result in all_results)
    print(f"\nTotal: {passed_count}/{len(all_results)} cases passed.")
    sys.exit(0 if passed_count == len(all_results) else 1)


def _parse_args() -> argparse.Namespace:
    """Read which agent to evaluate (or --all) and an optional model override."""
    parser = argparse.ArgumentParser(
        description="Run agents' evals.yaml cases against local Ollama."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("agent_id", nargs="?", help="Agent folder, e.g. weather_helper")
    target.add_argument(
        "--all", action="store_true", help="Run every agent that has an evals file."
    )
    parser.add_argument("--model", help="Ollama model to use instead of each agent's.")
    return parser.parse_args()


def _agents_with_evals(config: dict) -> list[str]:
    """Return the sorted names of agent folders that contain an evals file."""
    agents_folder = PROJECT_ROOT / config["agent"]["agents_folder"]
    evals_file_name = config["agent"]["evals_file_name"]
    return sorted(
        folder.name
        for folder in agents_folder.iterdir()
        if (folder / evals_file_name).exists()
    )


def _with_temp_storage(config: dict, temp_folder: Path) -> dict:
    """Return a copy of the settings whose database and files live in temp_folder."""
    # build_services joins these onto PROJECT_ROOT; an absolute path replaces it.
    eval_config = copy.deepcopy(config)
    eval_config["storage"]["database_file"] = str(temp_folder / "factory.db")
    eval_config["storage"]["artifacts_folder"] = str(temp_folder / "artifacts")
    eval_config["storage"]["uploads_folder"] = str(temp_folder / "uploads")
    eval_config["sandbox"]["working_folder"] = str(temp_folder / "sandbox")
    return eval_config


def _evaluate_agent(
    agent_id: str,
    services: FactoryServices,
    config: dict,
    model_override: str | None,
) -> list[EvalResult]:
    """Run one agent's evals, print its table, save its JSON report, return results."""
    agent = services.loader.load_one(agent_id)
    suite = load_eval_suite(agent.folder / config["agent"]["evals_file_name"])
    model_used = model_override or agent.model
    print(f"\n{agent_id} ({model_used}): running {len(suite.cases)} case(s)...")

    results = AgentEvaluator(services.runner).run_suite(agent, suite, model_override)
    reports_folder = PROJECT_ROOT / config["evals"]["reports_folder"]
    report_file = _write_report(agent_id, model_used, results, reports_folder)
    _print_table(results, report_file)
    return results


def _write_report(
    agent_id: str,
    model_used: str,
    results: list[EvalResult],
    reports_folder: Path,
) -> Path:
    """Save one agent's run as JSON in reports_folder, named by agent and UTC time."""
    ran_at = datetime.now(timezone.utc)
    reports_folder.mkdir(parents=True, exist_ok=True)
    report_file = reports_folder / f"{agent_id}_{ran_at:%Y%m%dT%H%M%SZ}.json"
    report = {
        "agent_id": agent_id,
        "model": model_used,
        "ran_at": ran_at.isoformat(),
        "passed_count": sum(result.passed for result in results),
        "case_count": len(results),
        "results": [asdict(result) for result in results],
    }
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_file


def _print_table(results: list[EvalResult], report_file: Path) -> None:
    """Print one PASS/FAIL row per case, with the reasons under each failed row."""
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        tools = ", ".join(result.tools_called) or "-"
        timing = f"{result.duration_ms:>7} ms"
        print(f"  {status}  {result.case_name:<30} {timing}  tools: {tools}")
        for failure in result.failures:
            print(f"        - {failure}")
    passed_count = sum(result.passed for result in results)
    print(f"  {passed_count}/{len(results)} passed. Report: {report_file}")


if __name__ == "__main__":
    main()
