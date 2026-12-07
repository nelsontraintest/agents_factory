"""Load YAML settings files safely and fail early on missing files."""

from pathlib import Path

import yaml

# This file is app/config_loader.py, so the project root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "static" / "config" / "settings.yaml"


def load_yaml_file(yaml_file: Path) -> dict:
    """Read any YAML file and return its top-level dictionary."""
    # Stop early with a clear message if the YAML file does not exist.
    if not yaml_file.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_file}")

    # safe_load only reads plain data (text, numbers, lists, dicts), never code.
    with open(yaml_file, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    # Every config file in this project must start with key: value pairs.
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain 'key: value' pairs: {yaml_file}")

    return data


def load_config(config_file: Path = CONFIG_FILE) -> dict:
    """Read the main project settings from static/config/settings.yaml."""
    return load_yaml_file(config_file)
