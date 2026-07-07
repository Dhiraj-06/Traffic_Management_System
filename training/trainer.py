"""
Training loop orchestrator for Multi-Agent RL traffic control.
Manages the complete training pipeline: environment interaction,
experience collection, policy updates, and model checkpointing.
"""

import os
import time
import numpy as np
import torch
from typing import Dict, Optional

from utils.config import Config
from utils.graph_builder import build_controlled_subgraph
from utils.logging_utils import get_logger, setup_logger
from env.sumo_env import SumoEnvironment
from agents.ppo_agent import PPOAgent
from agents.replay_buffer import RolloutBuffer
from training.logger import MetricsLogger

logger = get_logger("trainer")


class Trainer:
    """
    Training loop orchestrator for cooperative MARL traffic control.
    
    Manages:
    1. Environment creation and reset
    2. Multi-agent action selection
    3. Experience collection into rollout buffer
    4. PPO policy updates
    5. Periodic evaluation and model saving
    6. Comparison experiments (with/without communication)
    """

    def __init__(self, config: Config):
        """
        Initialize trainer from configuration.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.project_root = config.get("project_root", ".")

        # Setup logging
        log_dir = os.path.join(self.project_root, config.training.log_dir)
        setup_logger("marl_traffic", log_dir=log_dir)

        # Build graph topology
        net_file = os.path.join(self.project_root, config.sumo.net_file)
        controlled_ids = config.get("controlled_intersections")

        # Try to load the TL network, fall back to original
        if not os.path.exists(net_file):
            net_file = os.path.join(self.project_root, config.sumo.original_net)

        self.edge_index, self.adj_matrix, self.id_to_idx, self.positions = \
            build_controlled_subgraph(net_file, controlled_ids)

        self.agent_ids = controlled_ids
        self.num_agents = len(controlled_ids)

        # Initialize PPO agent
        self.agent = PPOAgent(
            obs_dim=config.agent.obs_dim,
            action_dim=config.agent.action_dim,
            hidden_dim=config.agent.hidden_dim,
            embedding_dim=config.agent.embedding_dim,
            lr=config.ppo.lr,
            gamma=config.ppo.gamma,
            gae_lambda=config.ppo.gae_lambda,
            clip_epsilon=config.ppo.clip_epsilon,
            entropy_coef=config.ppo.entropy_coef,
            value_loss_coef=config.ppo.value_loss_coef,
            max_grad_norm=config.ppo.max_grad_norm,
            ppo_epochs=config.ppo.ppo_epochs,
            batch_size=config.ppo.batch_size,
            gnn_config=config.get("gnn"),
            comm_config=config.get("communication"),
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(
            num_agents=self.num_agents,
            obs_dim=config.agent.obs_dim,
            buffer_size=config.ppo.rollout_length,
        )

        # Metrics logger
        self.metrics = MetricsLogger(log_dir=log_dir)

        # Model save directory
        self.model_dir = os.path.join(self.project_root, config.training.model_dir)
        os.makedirs(self.model_dir, exist_ok=True)

        logger.info(f"Trainer initialized with {self.num_agents} agents")
        logger.info(f"Device: {self.agent.device}")
        logger.info(f"Adjacency matrix:\n{self.adj_matrix}")

    def create_env(self, use_gui: bool = False) -> SumoEnvironment:
        """Create a SUMO environment instance."""
        cfg = self.config

        # Determine which network file to use
        net_file = cfg.sumo.net_file
        net_path = os.path.join(self.project_root, net_file)
        if not os.path.exists(net_path):
            net_file = cfg.sumo.original_net

        return SumoEnvironment(
            net_file=net_file,
            route_file=cfg.sumo.route_file,
            controlled_intersections=cfg.get("controlled_intersections"),
            use_gui=use_gui,
            max_steps=cfg.sumo.max_steps,
            delta_time=cfg.sumo.delta_time,
            yellow_time=cfg.sumo.yellow_time,
            min_green=cfg.sumo.min_green,
            sensor_failure_prob=cfg.robustness.sensor_failure_prob,
            failure_mask_ratio=cfg.robustness.failure_mask_ratio,
            project_root=self.project_root,
        )

    def train(
        self,
        num_episodes: int = None,
        use_gui: bool = False,
        communication_enabled: bool = True,
    ) -> None:
        """
        Run the full training loop.
        
        Args:
            num_episodes: Number of training episodes.
            use_gui: Launch SUMO with GUI.
            communication_enabled: Enable GNN communication.
        """
        num_episodes = num_episodes or self.config.training.num_episodes
        self.agent.set_communication(communication_enabled)

        logger.info(f"Starting training: {num_episodes} episodes, "
                     f"Communication: {'ON' if communication_enabled else 'OFF'}")

        env = self.create_env(use_gui=use_gui)

        try:
            for episode in range(1, num_episodes + 1):
                self.metrics.start_episode(episode, communication_enabled)
                episode_loss = self._run_episode(env, episode)
                summary = self.metrics.end_episode(episode_loss)

                # Save model periodically
                if episode % self.config.training.save_interval == 0:
                    model_path = os.path.join(
                        self.model_dir,
                        f"model_ep{episode}.pt"
                    )
                    self.agent.save(model_path)
                    logger.info(f"Model saved: {model_path}")

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        except Exception as e:
            logger.error(f"Training error: {e}")
            raise
        finally:
            env.close()

        # Save final model
        final_path = os.path.join(self.model_dir, "model_final.pt")
        self.agent.save(final_path)
        logger.info(f"Final model saved: {final_path}")

    def _run_episode(
        self,
        env: SumoEnvironment,
        episode: int,
    ) -> Dict[str, float]:
        """
        Run a single training episode.
        
        Args:
            env: SUMO environment.
            episode: Episode number.
        
        Returns:
            Loss metrics from policy update.
        """
        observations = env.reset()
        self.buffer.reset()
        done = False
        total_loss = {"policy_loss": 0, "value_loss": 0, "entropy": 0}
        num_updates = 0

        while not done:
            # Select actions for all agents
            actions, log_probs, values = self.agent.select_actions(
                observations, self.agent_ids, self.adj_matrix
            )

            # Environment step
            next_observations, rewards, done, info = env.step(actions)

            # Store experience
            self.buffer.add(
                observations=observations,
                actions=actions,
                rewards=rewards,
                values=values,
                log_probs=log_probs,
                done=done,
                agent_ids=self.agent_ids,
            )

            # Log step metrics
            self.metrics.log_step(rewards, info)

            # Policy update when buffer is full
            if self.buffer.is_full():
                rollout_data = self.buffer.get_data()
                loss = self.agent.update(rollout_data, self.adj_matrix)
                for k in total_loss:
                    total_loss[k] += loss.get(k, 0)
                num_updates += 1
                self.buffer.reset()

            observations = next_observations

        # Final update with remaining data
        if len(self.buffer) > 0:
            rollout_data = self.buffer.get_data()
            loss = self.agent.update(rollout_data, self.adj_matrix)
            for k in total_loss:
                total_loss[k] += loss.get(k, 0)
            num_updates += 1

        # Average losses
        avg_loss = {
            k: v / max(num_updates, 1) for k, v in total_loss.items()
        }
        return avg_loss

    def evaluate(
        self,
        num_episodes: int = 5,
        use_gui: bool = False,
        communication_enabled: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate the trained policy.
        
        Args:
            num_episodes: Number of evaluation episodes.
            use_gui: Show SUMO GUI.
            communication_enabled: Enable communication.
        
        Returns:
            Average metrics across evaluation episodes.
        """
        self.agent.set_communication(communication_enabled)
        env = self.create_env(use_gui=use_gui)

        eval_metrics = {
            "avg_reward": [],
            "avg_waiting_time": [],
            "avg_queue_length": [],
            "avg_throughput": [],
        }

        try:
            for ep in range(num_episodes):
                observations = env.reset()
                done = False
                ep_rewards = []
                ep_waiting = []
                ep_queue = []
                ep_throughput = []

                while not done:
                    actions, _, _ = self.agent.select_actions(
                        observations, self.agent_ids, self.adj_matrix,
                        deterministic=True,
                    )
                    observations, rewards, done, info = env.step(actions)

                    ep_rewards.append(np.mean(list(rewards.values())))
                    if "global" in info:
                        ep_waiting.append(info["global"]["avg_waiting_time"])
                        ep_queue.append(info["global"]["avg_queue_length"])
                        ep_throughput.append(info["global"]["total_throughput"])

                eval_metrics["avg_reward"].append(np.mean(ep_rewards))
                eval_metrics["avg_waiting_time"].append(np.mean(ep_waiting))
                eval_metrics["avg_queue_length"].append(np.mean(ep_queue))
                eval_metrics["avg_throughput"].append(np.mean(ep_throughput))

        finally:
            env.close()

        # Average across episodes
        result = {k: float(np.mean(v)) for k, v in eval_metrics.items()}

        mode = "WITH" if communication_enabled else "WITHOUT"
        logger.info(f"Evaluation {mode} communication: {result}")
        return result

    def run_comparison(
        self,
        num_eval_episodes: int = 5,
    ) -> Dict:
        """
        Compare performance with and without communication.
        
        Returns:
            Comparison results dict.
        """
        logger.info("=== Running comparison: WITH communication ===")
        comm_results = self.evaluate(
            num_episodes=num_eval_episodes,
            communication_enabled=True,
        )

        logger.info("=== Running comparison: WITHOUT communication ===")
        no_comm_results = self.evaluate(
            num_episodes=num_eval_episodes,
            communication_enabled=False,
        )

        self.metrics.save_comparison(comm_results, no_comm_results)

        return {
            "with_communication": comm_results,
            "without_communication": no_comm_results,
        }

    def load_model(self, path: str) -> None:
        """Load a saved model."""
        self.agent.load(path)
        logger.info(f"Model loaded from {path}")
