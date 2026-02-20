"""Modern reinforcement learning algorithms for embodied AI."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from abc import ABC, abstractmethod
from collections import deque
import random

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.vec_env import VecMonitor

from utils import get_device, set_seed, MetricsTracker


class BaseRLAlgorithm(ABC):
    """Base class for RL algorithms."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None
    ):
        """Initialize base RL algorithm.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            learning_rate: Learning rate
            device: Device for computation
            seed: Random seed
        """
        if seed is not None:
            set_seed(seed)
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.device = device or get_device()
        
        self.logger = logging.getLogger(__name__)
        self.metrics_tracker = MetricsTracker()
    
    @abstractmethod
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action given state.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update the algorithm with a batch of experience.
        
        Args:
            batch: Batch of experience
            
        Returns:
            Dictionary of training metrics
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save the model.
        
        Args:
            path: Path to save the model
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load the model.
        
        Args:
            path: Path to load the model from
        """
        pass


class QLearningAgent(BaseRLAlgorithm):
    """Q-learning agent for discrete action spaces."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.9,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        **kwargs
    ):
        """Initialize Q-learning agent.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            learning_rate: Learning rate for Q-learning
            discount_factor: Discount factor for future rewards
            epsilon: Exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon value
        """
        super().__init__(state_dim, action_dim, learning_rate, **kwargs)
        
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        self.q_table = np.zeros((state_dim, action_dim))
        
        self.logger.info(f"Initialized Q-learning agent with Q-table shape: {self.q_table.shape}")
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        else:
            return np.argmax(self.q_table[state])
    
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update Q-table using Q-learning update rule.
        
        Args:
            batch: Batch containing states, actions, rewards, next_states
            
        Returns:
            Dictionary of training metrics
        """
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        
        total_error = 0.0
        
        for i in range(len(states)):
            state = states[i]
            action = actions[i]
            reward = rewards[i]
            next_state = next_states[i]
            
            # Q-learning update
            current_q = self.q_table[state, action]
            next_max_q = np.max(self.q_table[next_state])
            target_q = reward + self.discount_factor * next_max_q
            
            error = target_q - current_q
            total_error += abs(error)
            
            self.q_table[state, action] += self.learning_rate * error
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        avg_error = total_error / len(states)
        
        metrics = {
            'avg_td_error': avg_error,
            'epsilon': self.epsilon,
            'max_q_value': np.max(self.q_table)
        }
        
        self.metrics_tracker.add_metric('td_error', avg_error)
        self.metrics_tracker.add_metric('epsilon', self.epsilon)
        
        return metrics
    
    def save(self, path: str) -> None:
        """Save Q-table and parameters.
        
        Args:
            path: Path to save the model
        """
        np.savez(path, 
                q_table=self.q_table,
                epsilon=self.epsilon,
                learning_rate=self.learning_rate,
                discount_factor=self.discount_factor)
        self.logger.info(f"Saved Q-learning model to {path}")
    
    def load(self, path: str) -> None:
        """Load Q-table and parameters.
        
        Args:
            path: Path to load the model from
        """
        data = np.load(path)
        self.q_table = data['q_table']
        self.epsilon = float(data['epsilon'])
        self.learning_rate = float(data['learning_rate'])
        self.discount_factor = float(data['discount_factor'])
        self.logger.info(f"Loaded Q-learning model from {path}")


class NeuralNetworkPolicy(nn.Module):
    """Neural network policy for continuous control."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = 'relu'
    ):
        """Initialize neural network policy.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
            activation: Activation function ('relu', 'tanh', 'sigmoid')
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build network
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                self._get_activation(activation),
                nn.LayerNorm(hidden_dim)
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Tanh())  # Output in [-1, 1]
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function.
        
        Args:
            activation: Activation function name
            
        Returns:
            Activation module
        """
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize network weights.
        
        Args:
            module: Network module
        """
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            state: Input state
            
        Returns:
            Action output
        """
        return self.network(state)


class PPOAgent(BaseRLAlgorithm):
    """PPO agent using stable-baselines3."""
    
    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        **kwargs
    ):
        """Initialize PPO agent.
        
        Args:
            env: Environment
            learning_rate: Learning rate
            n_steps: Number of steps per update
            batch_size: Batch size for training
            n_epochs: Number of training epochs per update
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_range: PPO clip range
            ent_coef: Entropy coefficient
            vf_coef: Value function coefficient
            max_grad_norm: Maximum gradient norm
        """
        super().__init__(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0] if hasattr(env.action_space, 'shape') else env.action_space.n,
            learning_rate=learning_rate,
            **kwargs
        )
        
        self.env = env
        
        # Create PPO model
        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            verbose=1,
            device=self.device
        )
        
        self.logger.info("Initialized PPO agent")
    
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action using PPO policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        action, _ = self.model.predict(state, deterministic=not training)
        return action
    
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update PPO model.
        
        Args:
            batch: Batch of experience (not used directly with SB3)
            
        Returns:
            Dictionary of training metrics
        """
        # SB3 handles its own updates
        return {'ppo_loss': 0.0}  # Placeholder
    
    def train(self, total_timesteps: int) -> None:
        """Train the PPO agent.
        
        Args:
            total_timesteps: Total training timesteps
        """
        self.model.learn(total_timesteps=total_timesteps)
    
    def save(self, path: str) -> None:
        """Save PPO model.
        
        Args:
            path: Path to save the model
        """
        self.model.save(path)
        self.logger.info(f"Saved PPO model to {path}")
    
    def load(self, path: str) -> None:
        """Load PPO model.
        
        Args:
            path: Path to load the model from
        """
        self.model = PPO.load(path, env=self.env)
        self.logger.info(f"Loaded PPO model from {path}")


class SACAgent(BaseRLAlgorithm):
    """SAC agent using stable-baselines3."""
    
    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        buffer_size: int = 1000000,
        learning_starts: int = 100,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: int = 1,
        gradient_steps: int = 1,
        ent_coef: str = 'auto',
        target_update_interval: int = 1,
        target_entropy: str = 'auto',
        **kwargs
    ):
        """Initialize SAC agent.
        
        Args:
            env: Environment
            learning_rate: Learning rate
            buffer_size: Replay buffer size
            learning_starts: Steps before learning starts
            batch_size: Batch size for training
            tau: Soft update coefficient
            gamma: Discount factor
            train_freq: Training frequency
            gradient_steps: Number of gradient steps per update
            ent_coef: Entropy coefficient
            target_update_interval: Target network update interval
            target_entropy: Target entropy
        """
        super().__init__(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0],
            learning_rate=learning_rate,
            **kwargs
        )
        
        self.env = env
        
        # Create SAC model
        self.model = SAC(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            ent_coef=ent_coef,
            target_update_interval=target_update_interval,
            target_entropy=target_entropy,
            verbose=1,
            device=self.device
        )
        
        self.logger.info("Initialized SAC agent")
    
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action using SAC policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        action, _ = self.model.predict(state, deterministic=not training)
        return action
    
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update SAC model.
        
        Args:
            batch: Batch of experience (not used directly with SB3)
            
        Returns:
            Dictionary of training metrics
        """
        # SB3 handles its own updates
        return {'sac_loss': 0.0}  # Placeholder
    
    def train(self, total_timesteps: int) -> None:
        """Train the SAC agent.
        
        Args:
            total_timesteps: Total training timesteps
        """
        self.model.learn(total_timesteps=total_timesteps)
    
    def save(self, path: str) -> None:
        """Save SAC model.
        
        Args:
            path: Path to save the model
        """
        self.model.save(path)
        self.logger.info(f"Saved SAC model to {path}")
    
    def load(self, path: str) -> None:
        """Load SAC model.
        
        Args:
            path: Path to load the model from
        """
        self.model = SAC.load(path, env=self.env)
        self.logger.info(f"Loaded SAC model from {path}")


def create_agent(
    algorithm: str,
    env,
    **kwargs
) -> BaseRLAlgorithm:
    """Create an RL agent.
    
    Args:
        algorithm: Algorithm name ('qlearning', 'ppo', 'sac')
        env: Environment
        **kwargs: Additional arguments
        
    Returns:
        RL agent instance
    """
    if algorithm.lower() == 'qlearning':
        return QLearningAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            **kwargs
        )
    elif algorithm.lower() == 'ppo':
        return PPOAgent(env, **kwargs)
    elif algorithm.lower() == 'sac':
        return SACAgent(env, **kwargs)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
