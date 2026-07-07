"""
Configuration loader for MARL Traffic Control System.
Loads hyperparameters from config.yaml with sensible defaults.
"""

import os
import yaml
from typing import Any, Dict, Optional


# Default configuration values
DEFAULTS = {
    "sumo": {
        "net_file": "grid_tl.net.xml",
        "route_file": "routes.rou.xml",
        "sumocfg": "simulation_tl.sumocfg",
        "original_net": "grid.net.xml",
        "gui": False,
        "max_steps": 3600,
        "delta_time": 5,
        "yellow_time": 3,
        "min_green": 10,
    },
    "controlled_intersections": ["B1", "B2", "C1", "C2"],
    "ppo": {
        "lr": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_epsilon": 0.2,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,
        "max_grad_norm": 0.5,
        "ppo_epochs": 4,
        "batch_size": 64,
        "rollout_length": 128,
    },
    "gnn": {
        "hidden_dim": 64,
        "num_heads": 4,
        "num_layers": 2,
        "dropout": 0.1,
        "use_residual": True,
    },
    "communication": {
        "enabled": True,
        "hidden_dim": 64,
        "gate_threshold": 0.5,
        "use_gating": True,
    },
    "agent": {
        "obs_dim": 20,
        "action_dim": 4,
        "hidden_dim": 128,
        "embedding_dim": 64,
    },
    "training": {
        "num_episodes": 200,
        "eval_interval": 10,
        "save_interval": 20,
        "log_dir": "logs",
        "model_dir": "models",
        "seed": 42,
    },
    "robustness": {
        "sensor_failure_prob": 0.0,
        "failure_mask_ratio": 0.3,
    },
    "data": {
        "traffic_density": "medium",
        "num_vehicles": 3600,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dictionaries. Override values take precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class Config:
    """
    Configuration manager for the MARL traffic control system.
    
    Loads settings from a YAML file and provides attribute-style access.
    Falls back to defaults for any missing values.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML config file. If None, uses defaults.
        """
        self._data = DEFAULTS.copy()

        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                user_config = yaml.safe_load(f) or {}
            self._data = deep_merge(DEFAULTS, user_config)

        # Store the project root directory
        if config_path:
            self._data["project_root"] = os.path.dirname(os.path.abspath(config_path))
        else:
            self._data["project_root"] = os.getcwd()

    def get(self, key: str, default: Any = None) -> Any:
        """Get a top-level config value."""
        return self._data.get(key, default)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return super().__getattribute__(name)
        val = self._data.get(name)
        if val is None:
            raise AttributeError(f"Config has no attribute '{name}'")
        if isinstance(val, dict):
            return ConfigSection(val)
        return val

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def to_dict(self) -> Dict:
        """Return full config as dictionary."""
        return self._data.copy()


class ConfigSection:
    """Provides attribute-style access to a config sub-dictionary."""

    def __init__(self, data: dict):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return super().__getattribute__(name)
        val = self._data.get(name)
        if val is None:
            raise AttributeError(f"ConfigSection has no attribute '{name}'")
        if isinstance(val, dict):
            return ConfigSection(val)
        return val

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict:
        return self._data.copy()


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config.yaml. Auto-detects if None.
    
    Returns:
        Config object with all settings.
    """
    if config_path is None:
        # Try to find config.yaml in common locations
        candidates = [
            os.path.join(os.getcwd(), "config.yaml"),
            os.path.join(os.path.dirname(__file__), "..", "config.yaml"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                config_path = candidate
                break

    return Config(config_path)
