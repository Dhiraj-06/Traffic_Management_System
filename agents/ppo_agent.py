"""
PPO (Proximal Policy Optimization) Agent for multi-agent traffic control.

Implements a shared-policy Actor-Critic architecture where all intersection
agents share the same neural network weights (parameter sharing).
During execution, each agent uses its own observation independently.

The agent integrates with the GAT and communication modules to produce
GNN-enhanced state representations for decision making.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional

from gnn.gat_model import GATModel
from communication.gating import GatedCommunication


class ActorCritic(nn.Module):
    """
    Actor-Critic neural network with GNN-based state processing.
    
    Architecture:
    1. Raw observations → GAT → refined embeddings
    2. Refined embeddings → Communication → enhanced embeddings
    3. Enhanced embeddings → Actor head → action probabilities
    4. Enhanced embeddings → Critic head → state value
    """

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 4,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        gnn_config: dict = None,
        comm_config: dict = None,
    ):
        """
        Initialize the Actor-Critic network.
        
        Args:
            obs_dim: Observation dimension per agent.
            action_dim: Number of discrete actions.
            hidden_dim: Hidden layer size for actor/critic MLPs.
            embedding_dim: Embedding dimension from GNN.
            gnn_config: GAT configuration dict.
            comm_config: Communication configuration dict.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim

        # GNN module for processing multi-agent observations
        gnn_cfg = gnn_config or {}
        self.gnn = GATModel(
            obs_dim=obs_dim,
            hidden_dim=gnn_cfg.get("hidden_dim", 64),
            embedding_dim=embedding_dim,
            num_heads=gnn_cfg.get("num_heads", 4),
            num_layers=gnn_cfg.get("num_layers", 2),
            dropout=gnn_cfg.get("dropout", 0.1),
            use_residual=gnn_cfg.get("use_residual", True),
        )

        # Communication module
        comm_cfg = comm_config or {}
        self.communication = GatedCommunication(
            embedding_dim=embedding_dim,
            comm_hidden_dim=comm_cfg.get("hidden_dim", 64),
            num_heads=gnn_cfg.get("num_heads", 4),
            threshold=comm_cfg.get("gate_threshold", 0.5),
            use_gating=comm_cfg.get("use_gating", True),
            dropout=gnn_cfg.get("dropout", 0.1),
        )

        # Actor head (policy): produces action probabilities
        self.actor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        # Critic head (value function): produces state value
        self.critic = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        observations: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[dict]]:
        """
        Forward pass through the full model.
        
        Args:
            observations: All agents' observations (N, obs_dim).
            adj: Adjacency matrix (N, N).
            return_attention: Return attention weights for visualization.
        
        Returns:
            action_logits: Action logits per agent (N, action_dim).
            values: State values per agent (N, 1).
            attention_info: Dict with GNN and comm attention (if requested).
        """
        # 1. Process through GNN
        embeddings, gnn_attention = self.gnn(
            observations, adj, return_attention=return_attention
        )

        # 2. Communication between agents
        enhanced, comm_attention, gate_values = self.communication(
            embeddings, adj, return_attention=return_attention
        )

        # 3. Actor and critic heads
        action_logits = self.actor(enhanced)    # (N, action_dim)
        values = self.critic(enhanced)           # (N, 1)

        attention_info = None
        if return_attention:
            attention_info = {
                "gnn_attention": gnn_attention,
                "comm_attention": comm_attention,
                "gate_values": gate_values,
            }

        return action_logits, values, attention_info

    def get_action(
        self,
        observations: torch.Tensor,
        adj: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions from the policy.
        
        Args:
            observations: Agent observations (N, obs_dim).
            adj: Adjacency matrix (N, N).
            deterministic: If True, take argmax actions.
        
        Returns:
            actions: Selected actions (N,).
            log_probs: Log probabilities of selected actions (N,).
            values: State values (N,).
        """
        action_logits, values, _ = self.forward(observations, adj)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            actions = probs.argmax(dim=-1)
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)
        return actions, log_probs, values.squeeze(-1)

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        adj: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Args:
            observations: Agent observations (N, obs_dim).
            adj: Adjacency matrix (N, N).
            actions: Previously taken actions (N,).
        
        Returns:
            log_probs: Log prob of given actions (N,).
            values: State values (N,).
            entropy: Policy entropy (N,).
        """
        action_logits, values, _ = self.forward(observations, adj)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    def set_communication(self, enabled: bool) -> None:
        """Toggle communication on/off."""
        self.communication.set_communication(enabled)


class PPOAgent:
    """
    PPO Agent managing the shared actor-critic policy.
    
    Handles:
    - Action selection for all agents
    - Policy updates using clipped PPO objective
    - Model saving and loading
    """

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 4,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        gnn_config: dict = None,
        comm_config: dict = None,
        device: str = "auto",
    ):
        """Initialize PPO agent with all hyperparameters."""
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # Actor-Critic model
        self.model = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            gnn_config=gnn_config,
            comm_config=comm_config,
        ).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        agent_ids: List[str],
        adj: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, float]]:
        """
        Select actions for all agents given their observations.
        
        Args:
            observations: Dict of observations per agent.
            agent_ids: Ordered list of agent IDs.
            adj: Adjacency matrix.
            deterministic: Take greedy actions.
        
        Returns:
            actions: Dict of actions per agent.
            log_probs: Dict of log probabilities per agent.
            values: Dict of state values per agent.
        """
        # Stack observations in order
        obs_np = np.stack([observations[aid] for aid in agent_ids])
        obs_tensor = torch.FloatTensor(obs_np).to(self.device)
        adj_tensor = torch.FloatTensor(adj).to(self.device)

        with torch.no_grad():
            action_tensor, log_prob_tensor, value_tensor = self.model.get_action(
                obs_tensor, adj_tensor, deterministic=deterministic
            )

        actions = {
            aid: action_tensor[i].item()
            for i, aid in enumerate(agent_ids)
        }
        log_probs = {
            aid: log_prob_tensor[i].item()
            for i, aid in enumerate(agent_ids)
        }
        values = {
            aid: value_tensor[i].item()
            for i, aid in enumerate(agent_ids)
        }

        return actions, log_probs, values

    def update(
        self,
        rollout_data: dict,
        adj: np.ndarray,
    ) -> Dict[str, float]:
        """
        Perform PPO policy update using collected rollout data.
        
        Args:
            rollout_data: Dict with keys 'observations', 'actions',
                         'log_probs', 'rewards', 'values', 'dones'.
                         Each is a list of per-step numpy arrays.
            adj: Adjacency matrix.
        
        Returns:
            Loss metrics dict.
        """
        # Convert rollout data to tensors
        obs = torch.FloatTensor(np.array(rollout_data["observations"])).to(self.device)
        actions = torch.LongTensor(np.array(rollout_data["actions"])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(rollout_data["log_probs"])).to(self.device)
        rewards = torch.FloatTensor(np.array(rollout_data["rewards"])).to(self.device)
        values = torch.FloatTensor(np.array(rollout_data["values"])).to(self.device)
        dones = torch.FloatTensor(np.array(rollout_data["dones"])).to(self.device)
        adj_tensor = torch.FloatTensor(adj).to(self.device)

        # Shape: (T, N, ...) where T = timesteps, N = num_agents
        T, N = obs.shape[0], obs.shape[1]

        # Compute GAE advantages
        advantages, returns = self._compute_gae(rewards, values, dones)

        # Flatten for batch processing
        obs_flat = obs.view(T * N, -1)
        actions_flat = actions.view(T * N)
        old_log_probs_flat = old_log_probs.view(T * N)
        advantages_flat = advantages.view(T * N)
        returns_flat = returns.view(T * N)

        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (
            advantages_flat.std() + 1e-8
        )

        # PPO update epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        for _ in range(self.ppo_epochs):
            # Shuffle and create mini-batches
            indices = torch.randperm(T * N)
            for start in range(0, T * N, self.batch_size):
                end = min(start + self.batch_size, T * N)
                batch_idx = indices[start:end]

                batch_obs = obs_flat[batch_idx]
                batch_actions = actions_flat[batch_idx]
                batch_old_log_probs = old_log_probs_flat[batch_idx]
                batch_advantages = advantages_flat[batch_idx]
                batch_returns = returns_flat[batch_idx]

                # Evaluate current policy
                new_log_probs, new_values, entropy = self.model.evaluate_actions(
                    batch_obs, adj_tensor, batch_actions
                )

                # PPO clipped objective
                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value function loss
                value_loss = F.mse_loss(new_values, batch_returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.value_loss_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += -entropy_loss.item()
                num_updates += 1

        return {
            "policy_loss": total_policy_loss / max(num_updates, 1),
            "value_loss": total_value_loss / max(num_updates, 1),
            "entropy": total_entropy / max(num_updates, 1),
        }

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            rewards: (T, N) reward tensor.
            values: (T, N) value tensor.
            dones: (T, N) done flags.
        
        Returns:
            advantages: (T, N) advantage estimates.
            returns: (T, N) return estimates.
        """
        T, N = rewards.shape
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(N, device=rewards.device)

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = torch.zeros(N, device=rewards.device)
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def save(self, path: str) -> None:
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    def set_communication(self, enabled: bool) -> None:
        """Toggle communication for comparison experiments."""
        self.model.set_communication(enabled)
