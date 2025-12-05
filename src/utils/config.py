"""
Configuration Management Module
===============================

Handles loading and management of configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to the configuration file.
                    If None, uses default config/config.yaml.

    Returns:
        Dictionary containing configuration parameters.
    """
    if config_path is None:
        # Default to config/config.yaml relative to project root
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def get_project_root() -> Path:
    """
    Get the project root directory.

    Returns:
        Path to the project root.
    """
    return Path(__file__).parent.parent.parent


def get_data_path(data_type: str = "raw") -> Path:
    """
    Get path to data directory.

    Args:
        data_type: Type of data directory ('raw', 'interim', 'processed').

    Returns:
        Path to the data directory.
    """
    config = load_config()
    project_root = get_project_root()
    return project_root / config["paths"]["data"][data_type]


def get_model_path(model_type: str = "best_model") -> Path:
    """
    Get path to model directory.

    Args:
        model_type: Type of model directory ('baseline', 'advanced', 'best_model').

    Returns:
        Path to the model directory.
    """
    config = load_config()
    project_root = get_project_root()
    return project_root / config["paths"]["models"][model_type]


def get_reports_path(report_type: str = "figures") -> Path:
    """
    Get path to reports directory.

    Args:
        report_type: Type of reports directory ('figures', 'metrics').

    Returns:
        Path to the reports directory.
    """
    config = load_config()
    project_root = get_project_root()
    return project_root / config["paths"]["reports"][report_type]
