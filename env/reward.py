"""
Reward functions for multi-agent traffic signal control.
Supports multiple reward formulations for research experimentation.
"""

import numpy as np
from typing import Dict, List, Optional


class RewardCalculator:
    """
    Computes rewards for traffic signal agents.
    
    Supports multiple reward functions:
    - Waiting time reduction
    - Queue length minimization
    - Throughput maximization
    - Pressure-based reward
    - Combined weighted reward
    """

    def __init__(
        self,
        waiting_time_weight: float = 0.5,
        queue_length_weight: float = 0.3,
        throughput_weight: float = 0.2,
        reward_type: str = "combined",
    ):
        """
        Initialize reward calculator.
        
        Args:
            waiting_time_weight: Weight for waiting time component.
            queue_length_weight: Weight for queue length component.
            throughput_weight: Weight for throughput component.
            reward_type: One of "waiting_time", "queue_length",
                        "throughput", "pressure", "combined".
        """
        self.wt_weight = waiting_time_weight
        self.ql_weight = queue_length_weight
        self.tp_weight = throughput_weight
        self.reward_type = reward_type

        # Store previous values for delta-based rewards
        self._prev_waiting: Dict[str, float] = {}
        self._prev_queue: Dict[str, float] = {}

    def reset(self) -> None:
        """Reset stored previous values at episode start."""
        self._prev_waiting.clear()
        self._prev_queue.clear()

    def compute_reward(
        self,
        ts_id: str,
        waiting_time: float,
        queue_length: float,
        throughput: float,
        pressure: float,
    ) -> float:
        """
        Compute reward for a single traffic signal agent.
        
        The reward is designed to encourage:
        - Reduction in waiting time (negative reward for increase)
        - Shorter queue lengths
        - Higher throughput
        
        Args:
            ts_id: Traffic signal identifier.
            waiting_time: Current total waiting time.
            queue_length: Current total queue length.
            throughput: Current throughput (vehicles passed).
            pressure: Current intersection pressure.
        
        Returns:
            Scalar reward value.
        """
        if self.reward_type == "waiting_time":
            return self._waiting_time_reward(ts_id, waiting_time)
        elif self.reward_type == "queue_length":
            return self._queue_length_reward(ts_id, queue_length)
        elif self.reward_type == "throughput":
            return self._throughput_reward(throughput)
        elif self.reward_type == "pressure":
            return self._pressure_reward(pressure)
        else:  # combined
            return self._combined_reward(
                ts_id, waiting_time, queue_length, throughput
            )

    def _waiting_time_reward(self, ts_id: str, waiting_time: float) -> float:
        """
        Reward based on change in waiting time.
        Negative reward proportional to waiting time increase.
        """
        prev = self._prev_waiting.get(ts_id, 0.0)
        self._prev_waiting[ts_id] = waiting_time
        # Reward is negative change (decrease is good)
        delta = waiting_time - prev
        return -delta / 100.0  # Scale to reasonable range

    def _queue_length_reward(self, ts_id: str, queue_length: float) -> float:
        """Reward based on current queue length (shorter is better)."""
        prev = self._prev_queue.get(ts_id, 0.0)
        self._prev_queue[ts_id] = queue_length
        return -queue_length / 15.0  # Normalized

    def _throughput_reward(self, throughput: float) -> float:
        """Reward proportional to throughput."""
        return throughput / 10.0

    def _pressure_reward(self, pressure: float) -> float:
        """Reward based on intersection pressure (lower is better)."""
        return -abs(pressure) / 10.0

    def _combined_reward(
        self,
        ts_id: str,
        waiting_time: float,
        queue_length: float,
        throughput: float,
    ) -> float:
        """
        Combined weighted reward from multiple components.
        
        R = -w1 * Δwaiting_time - w2 * queue_length + w3 * throughput
        """
        # Waiting time delta
        prev_wt = self._prev_waiting.get(ts_id, 0.0)
        self._prev_waiting[ts_id] = waiting_time
        wt_reward = -(waiting_time - prev_wt) / 100.0

        # Queue length (current)
        ql_reward = -queue_length / 15.0
        self._prev_queue[ts_id] = queue_length

        # Throughput
        tp_reward = throughput / 10.0

        # Weighted combination
        reward = (
            self.wt_weight * wt_reward
            + self.ql_weight * ql_reward
            + self.tp_weight * tp_reward
        )

        return float(np.clip(reward, -10.0, 10.0))
