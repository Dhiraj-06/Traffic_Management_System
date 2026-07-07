"""
Training metrics logger.
Tracks episode-level and step-level metrics, saves to CSV for dashboard,
and provides real-time logging during training.
"""

import os
import csv
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any

import numpy as np
from utils.logging_utils import get_logger

logger = get_logger("metrics")


class MetricsLogger:
    """
    Comprehensive metrics logger for MARL training.
    
    Tracks:
    - Episode rewards, waiting times, queue lengths, throughput
    - Policy loss, value loss, entropy
    - Communication vs no-communication comparison data
    - Per-step granular data for dashboard visualization
    """

    def __init__(self, log_dir: str = "logs"):
        """
        Initialize metrics logger.
        
        Args:
            log_dir: Directory to save log files.
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Episode-level tracking
        self.episode_data: List[Dict[str, Any]] = []
        self.current_episode: Dict[str, Any] = {}
        self.step_rewards: List[float] = []
        self.step_waiting_times: List[float] = []
        self.step_queue_lengths: List[float] = []
        self.step_throughputs: List[float] = []

        # Training run metadata
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_time = time.time()

        # CSV file paths
        self.episode_csv = os.path.join(log_dir, f"episodes_{self.run_id}.csv")
        self.comparison_csv = os.path.join(log_dir, "comparison_results.csv")

        # Initialize CSV headers
        self._init_episode_csv()

    def _init_episode_csv(self):
        """Initialize episode CSV with headers."""
        headers = [
            "episode", "avg_reward", "total_reward",
            "avg_waiting_time", "avg_queue_length", "avg_throughput",
            "policy_loss", "value_loss", "entropy",
            "communication_enabled", "duration_seconds",
        ]
        with open(self.episode_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def start_episode(self, episode: int, communication_enabled: bool = True):
        """Start tracking a new episode."""
        self.current_episode = {
            "episode": episode,
            "communication_enabled": communication_enabled,
            "start_time": time.time(),
        }
        self.step_rewards.clear()
        self.step_waiting_times.clear()
        self.step_queue_lengths.clear()
        self.step_throughputs.clear()

    def log_step(
        self,
        rewards: Dict[str, float],
        info: Dict[str, Any],
    ):
        """
        Log metrics for a single environment step.
        
        Args:
            rewards: Per-agent rewards.
            info: Info dict from environment.
        """
        avg_reward = np.mean(list(rewards.values()))
        self.step_rewards.append(avg_reward)

        if "global" in info:
            self.step_waiting_times.append(info["global"].get("avg_waiting_time", 0))
            self.step_queue_lengths.append(info["global"].get("avg_queue_length", 0))
            self.step_throughputs.append(info["global"].get("total_throughput", 0))

    def end_episode(
        self,
        loss_metrics: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        End current episode and compute summary metrics.
        
        Args:
            loss_metrics: Dict with policy_loss, value_loss, entropy.
        
        Returns:
            Summary metrics for the episode.
        """
        duration = time.time() - self.current_episode.get("start_time", time.time())
        loss = loss_metrics or {}

        summary = {
            "episode": self.current_episode.get("episode", 0),
            "avg_reward": float(np.mean(self.step_rewards)) if self.step_rewards else 0.0,
            "total_reward": float(np.sum(self.step_rewards)) if self.step_rewards else 0.0,
            "avg_waiting_time": float(np.mean(self.step_waiting_times)) if self.step_waiting_times else 0.0,
            "avg_queue_length": float(np.mean(self.step_queue_lengths)) if self.step_queue_lengths else 0.0,
            "avg_throughput": float(np.mean(self.step_throughputs)) if self.step_throughputs else 0.0,
            "policy_loss": loss.get("policy_loss", 0.0),
            "value_loss": loss.get("value_loss", 0.0),
            "entropy": loss.get("entropy", 0.0),
            "communication_enabled": self.current_episode.get("communication_enabled", True),
            "duration_seconds": duration,
        }

        self.episode_data.append(summary)
        self._write_episode_csv(summary)

        # Log to console
        ep = summary["episode"]
        logger.info(
            f"Episode {ep:4d} | "
            f"Reward: {summary['avg_reward']:7.3f} | "
            f"Wait: {summary['avg_waiting_time']:7.1f} | "
            f"Queue: {summary['avg_queue_length']:5.1f} | "
            f"P.Loss: {summary['policy_loss']:.4f} | "
            f"Comm: {'ON' if summary['communication_enabled'] else 'OFF'}"
        )

        return summary

    def _write_episode_csv(self, summary: Dict):
        """Append episode summary to CSV."""
        with open(self.episode_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                summary["episode"],
                summary["avg_reward"],
                summary["total_reward"],
                summary["avg_waiting_time"],
                summary["avg_queue_length"],
                summary["avg_throughput"],
                summary["policy_loss"],
                summary["value_loss"],
                summary["entropy"],
                summary["communication_enabled"],
                summary["duration_seconds"],
            ])

    def save_comparison(
        self,
        comm_results: Dict[str, float],
        no_comm_results: Dict[str, float],
    ):
        """
        Save comparison results (with vs without communication).
        
        Args:
            comm_results: Metrics with communication enabled.
            no_comm_results: Metrics with communication disabled.
        """
        data = {
            "timestamp": datetime.now().isoformat(),
            "with_communication": comm_results,
            "without_communication": no_comm_results,
            "improvement": {
                key: comm_results.get(key, 0) - no_comm_results.get(key, 0)
                for key in comm_results
            },
        }

        json_path = os.path.join(self.log_dir, "comparison_results.json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("Comparison results saved to comparison_results.json")

    def get_episode_data(self) -> List[Dict]:
        """Get all episode data for plotting."""
        return self.episode_data

    def get_latest_csv(self) -> str:
        """Get path to the latest episode CSV."""
        return self.episode_csv
