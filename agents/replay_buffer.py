"""
Rollout buffer for PPO experience collection.
Stores trajectories from all agents for batch policy updates.
"""

import numpy as np
from typing import Dict, List, Optional


class RolloutBuffer:
    """
    Rollout buffer for collecting multi-agent experience.
    
    Stores trajectories of (obs, action, reward, value, log_prob, done)
    for all agents across multiple timesteps. Used for PPO batch updates.
    """

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        buffer_size: int = 128,
    ):
        """
        Initialize the rollout buffer.
        
        Args:
            num_agents: Number of agents.
            obs_dim: Observation dimension per agent.
            buffer_size: Maximum timesteps to store before update.
        """
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.buffer_size = buffer_size
        self.reset()

    def reset(self) -> None:
        """Clear the buffer for new rollout collection."""
        self.observations: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.rewards: List[np.ndarray] = []
        self.values: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.dones: List[np.ndarray] = []
        self.ptr = 0

    def add(
        self,
        observations: Dict[str, np.ndarray],
        actions: Dict[str, int],
        rewards: Dict[str, float],
        values: Dict[str, float],
        log_probs: Dict[str, float],
        done: bool,
        agent_ids: List[str],
    ) -> None:
        """
        Add a timestep of experience from all agents.
        
        Args:
            observations: Per-agent observations.
            actions: Per-agent actions.
            rewards: Per-agent rewards.
            values: Per-agent state values.
            log_probs: Per-agent action log probabilities.
            done: Episode done flag.
            agent_ids: Ordered agent ID list.
        """
        obs_arr = np.stack([observations[aid] for aid in agent_ids])
        act_arr = np.array([actions[aid] for aid in agent_ids])
        rew_arr = np.array([rewards[aid] for aid in agent_ids])
        val_arr = np.array([values[aid] for aid in agent_ids])
        lp_arr = np.array([log_probs[aid] for aid in agent_ids])
        done_arr = np.full(self.num_agents, float(done))

        self.observations.append(obs_arr)
        self.actions.append(act_arr)
        self.rewards.append(rew_arr)
        self.values.append(val_arr)
        self.log_probs.append(lp_arr)
        self.dones.append(done_arr)
        self.ptr += 1

    def is_full(self) -> bool:
        """Check if buffer has reached capacity."""
        return self.ptr >= self.buffer_size

    def get_data(self) -> dict:
        """
        Get all stored data as a dictionary of numpy arrays.
        
        Returns:
            Dict with keys: observations, actions, rewards, values,
            log_probs, dones. Each is (T, N, ...) shaped.
        """
        return {
            "observations": np.array(self.observations),   # (T, N, obs_dim)
            "actions": np.array(self.actions),               # (T, N)
            "rewards": np.array(self.rewards),               # (T, N)
            "values": np.array(self.values),                 # (T, N)
            "log_probs": np.array(self.log_probs),           # (T, N)
            "dones": np.array(self.dones),                   # (T, N)
        }

    def __len__(self) -> int:
        return self.ptr
