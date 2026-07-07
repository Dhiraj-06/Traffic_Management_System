"""
Multi-Agent SUMO Environment Wrapper.
Provides a gym-like interface for multi-agent traffic signal control
using the SUMO simulator via TraCI.

Each controlled intersection is an independent RL agent with its own
observation and action space, coordinated through shared policy weights.
"""

import os
import sys
import numpy as np
from typing import Dict, List, Tuple, Optional, Any

from env.traffic_signal import TrafficSignal
from env.reward import RewardCalculator
from utils.logging_utils import get_logger

logger = get_logger("sumo_env")


class SumoEnvironment:
    """
    Multi-Agent SUMO Traffic Light Control Environment.
    
    Wraps SUMO simulator via TraCI to provide a reinforcement learning
    interface for cooperative traffic signal control.
    
    Each controlled intersection acts as an independent agent that:
    - Observes local traffic conditions (queue, waiting time, density)
    - Selects traffic signal phases
    - Receives rewards based on traffic performance
    
    Attributes:
        agents: Dict of TrafficSignal controllers keyed by intersection ID.
        num_agents: Number of controlled intersections.
    """

    def __init__(
        self,
        net_file: str,
        route_file: str,
        controlled_intersections: List[str],
        use_gui: bool = False,
        max_steps: int = 3600,
        delta_time: int = 5,
        yellow_time: int = 3,
        min_green: int = 10,
        sensor_failure_prob: float = 0.0,
        failure_mask_ratio: float = 0.3,
        reward_type: str = "combined",
        sumo_seed: int = 42,
        project_root: str = ".",
    ):
        """
        Initialize SUMO environment.
        
        Args:
            net_file: Path to SUMO network file (.net.xml).
            route_file: Path to SUMO route file (.rou.xml).
            controlled_intersections: List of junction IDs to control.
            use_gui: Launch SUMO with GUI.
            max_steps: Maximum simulation steps per episode.
            delta_time: Seconds between agent decisions.
            yellow_time: Yellow phase duration.
            min_green: Minimum green phase duration.
            sensor_failure_prob: Probability of sensor failure per step.
            failure_mask_ratio: Fraction of features to mask on failure.
            reward_type: Reward function type.
            sumo_seed: Random seed for SUMO.
            project_root: Root directory for relative file paths.
        """
        self.net_file = os.path.join(project_root, net_file)
        self.route_file = os.path.join(project_root, route_file)
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.sensor_failure_prob = sensor_failure_prob
        self.failure_mask_ratio = failure_mask_ratio
        self.sumo_seed = sumo_seed
        self.project_root = project_root

        self.controlled_ids = controlled_intersections
        self.num_agents = len(controlled_intersections)

        # Initialize traffic signal controllers
        self.agents: Dict[str, TrafficSignal] = {}
        for ts_id in controlled_intersections:
            self.agents[ts_id] = TrafficSignal(
                ts_id=ts_id,
                delta_time=delta_time,
                yellow_time=yellow_time,
                min_green=min_green,
            )

        # Reward calculator
        self.reward_calc = RewardCalculator(reward_type=reward_type)

        # SUMO connection
        self.sumo = None
        self._step = 0
        self._episode = 0
        self._is_running = False

        # Check SUMO availability
        self._sumo_binary = self._find_sumo_binary()

    def _find_sumo_binary(self) -> str:
        """Find SUMO binary path."""
        if self.use_gui:
            binary = "sumo-gui"
        else:
            binary = "sumo"

        # Check SUMO_HOME environment variable
        sumo_home = os.environ.get("SUMO_HOME", "")
        if sumo_home:
            bin_path = os.path.join(sumo_home, "bin", binary)
            if os.path.exists(bin_path) or os.path.exists(bin_path + ".exe"):
                return bin_path

        # Fallback to PATH
        return binary

    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset the environment for a new episode.
        
        Starts/restarts the SUMO simulation and returns initial observations.
        
        Returns:
            observations: Dict mapping agent_id -> observation vector.
        """
        # Close any existing simulation
        if self._is_running:
            self.close()

        # Start SUMO
        self._start_sumo()
        self._step = 0
        self._episode += 1
        self._is_running = True

        # Reset reward calculator
        self.reward_calc.reset()

        # Initialize traffic signal controllers
        for ts in self.agents.values():
            ts.initialize(self.sumo)

        # Run a few warm-up steps
        for _ in range(self.delta_time):
            self.sumo.simulationStep()
            self._step += 1

        # Get initial observations
        observations = self._get_observations()
        return observations

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, Any]]:
        """
        Execute one environment step.
        
        Applies actions to all agents, advances the simulation,
        and returns new observations, rewards, done flag, and info.
        
        Args:
            actions: Dict mapping agent_id -> action (phase index).
        
        Returns:
            observations: New observations per agent.
            rewards: Reward per agent.
            done: Whether episode is finished.
            info: Additional information per agent.
        """
        # Apply actions to each traffic signal
        for ts_id, action in actions.items():
            if ts_id in self.agents:
                self.agents[ts_id].apply_action(action, self._step)

        # Advance simulation by delta_time steps
        for _ in range(self.delta_time):
            self.sumo.simulationStep()
            self._step += 1

            # Check if simulation is done
            if self._step >= self.max_steps:
                break

        # Get observations, rewards, and info
        observations = self._get_observations()
        rewards = self._get_rewards()
        done = self._step >= self.max_steps
        info = self._get_info()

        return observations, rewards, done, info

    def _start_sumo(self) -> None:
        """Start SUMO simulation via TraCI."""
        import traci

        sumo_cmd = [
            self._sumo_binary,
            "-n", self.net_file,
            "-r", self.route_file,
            "--no-step-log", "true",
            "--waiting-time-memory", "1000",
            "--no-warnings", "true",
            "--seed", str(self.sumo_seed),
            "--time-to-teleport", "-1",
        ]

        # Use a unique label for parallel execution
        label = f"sim_{self._episode}"
        try:
            traci.start(sumo_cmd, label=label)
            self.sumo = traci.getConnection(label)
        except Exception as e:
            logger.warning(f"Failed with label, trying default: {e}")
            traci.start(sumo_cmd)
            self.sumo = traci

        logger.info(f"SUMO started for episode {self._episode}")

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for all agents, optionally with sensor failure."""
        observations = {}
        for ts_id, ts in self.agents.items():
            obs = ts.get_state()

            # Simulate sensor failure (robustness test)
            if self.sensor_failure_prob > 0:
                if np.random.random() < self.sensor_failure_prob:
                    mask = np.random.random(obs.shape) > self.failure_mask_ratio
                    obs = obs * mask.astype(np.float32)

            observations[ts_id] = obs
        return observations

    def _get_rewards(self) -> Dict[str, float]:
        """Compute rewards for all agents."""
        rewards = {}
        for ts_id, ts in self.agents.items():
            rewards[ts_id] = self.reward_calc.compute_reward(
                ts_id=ts_id,
                waiting_time=ts.get_waiting_time(),
                queue_length=ts.get_queue_length(),
                throughput=ts.get_throughput(),
                pressure=ts.get_pressure(),
            )
        return rewards

    def _get_info(self) -> Dict[str, Dict]:
        """Get detailed info for all agents."""
        info = {}
        for ts_id, ts in self.agents.items():
            info[ts_id] = ts.get_info()
        info["sim_step"] = self._step
        info["episode"] = self._episode

        # Global metrics
        total_waiting = sum(ts.get_waiting_time() for ts in self.agents.values())
        total_queue = sum(ts.get_queue_length() for ts in self.agents.values())
        total_throughput = sum(ts.get_throughput() for ts in self.agents.values())
        info["global"] = {
            "total_waiting_time": total_waiting,
            "total_queue_length": total_queue,
            "total_throughput": total_throughput,
            "avg_waiting_time": total_waiting / max(self.num_agents, 1),
            "avg_queue_length": total_queue / max(self.num_agents, 1),
        }
        return info

    def close(self) -> None:
        """Close the SUMO simulation."""
        if self.sumo is not None:
            try:
                self.sumo.close()
            except Exception:
                pass
            self.sumo = None
        self._is_running = False

    def get_observation_dim(self) -> int:
        """Get the observation dimension per agent."""
        return 20  # 4 directions × 4 features + 4 phase one-hot

    def get_action_dim(self) -> int:
        """Get the action space size per agent."""
        return 4  # 4 traffic signal phases

    def __del__(self):
        """Cleanup on deletion."""
        self.close()
