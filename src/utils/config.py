"""Configuration loading utilities."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Load and cache the project configuration from ``config.yaml``.

    Returns:
        The parsed configuration as a nested dictionary.

    Raises:
        FileNotFoundError: If ``config.yaml`` is missing.
    """
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(*parts: str) -> Path:
    """Build an absolute path rooted at the project directory."""
    return PROJECT_ROOT.joinpath(*parts)
