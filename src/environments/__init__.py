"""Environment implementations for embodied AI navigation tasks."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Any, Union
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from abc import ABC, abstractmethod
import logging

from utils import SafetyLimits, normalize_angle, euclidean_distance


class BaseNavigationEnv(gym.Env, ABC):
    """Base class for navigation environments."""
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (10, 10),
        max_steps: int = 100,
        safety_limits: Optional[SafetyLimits] = None,
        render_mode: Optional[str] = None
    ):
        """Initialize base navigation environment.
        
        Args:
            grid_size: Size of the navigation grid
            max_steps: Maximum steps per episode
            safety_limits: Safety constraints
            render_mode: Rendering mode ('human', 'rgb_array', None)
        """
        super().__init__()
        
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.safety_limits = safety_limits or SafetyLimits()
        self.render_mode = render_mode
        
        self.logger = logging.getLogger(__name__)
        
        # State variables
        self.robot_position = np.array([0.0, 0.0])
        self.robot_orientation = 0.0
        self.target_position = np.array([0.0, 0.0])
        self.obstacles: List[np.ndarray] = []
        self.step_count = 0
        
        # Action and observation spaces
        self.action_space = self._get_action_space()
        self.observation_space = self._get_observation_space()
    
    @abstractmethod
    def _get_action_space(self) -> spaces.Space:
        """Get action space for the environment."""
        pass
    
    @abstractmethod
    def _get_observation_space(self) -> spaces.Space:
        """Get observation space for the environment."""
        pass
    
    @abstractmethod
    def _step_physics(self, action: Union[int, np.ndarray]) -> None:
        """Step the physics simulation.
        
        Args:
            action: Action to take
        """
        pass
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment.
        
        Args:
            seed: Random seed
            options: Reset options
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        # Reset state
        self.step_count = 0
        self.robot_position = np.array([0.0, 0.0])
        self.robot_orientation = 0.0
        
        # Set target position
        if options and 'target_position' in options:
            self.target_position = np.array(options['target_position'])
        else:
            self.target_position = self._generate_target_position()
        
        # Generate obstacles
        self.obstacles = self._generate_obstacles()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(
        self, action: Union[int, np.ndarray]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step the environment.
        
        Args:
            action: Action to take
            
        Returns:
            Observation, reward, terminated, truncated, info
        """
        self.step_count += 1
        
        # Store previous state for reward calculation
        prev_position = self.robot_position.copy()
        prev_distance = euclidean_distance(prev_position, self.target_position)
        
        # Apply action
        self._step_physics(action)
        
        # Get new state
        observation = self._get_observation()
        reward = self._calculate_reward(prev_position, prev_distance)
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _generate_target_position(self) -> np.ndarray:
        """Generate a random target position.
        
        Returns:
            Target position
        """
        # Generate position away from start
        while True:
            target = np.random.uniform(0, self.grid_size[0], 2)
            if euclidean_distance(target, self.robot_position) > 2.0:
                return target
    
    def _generate_obstacles(self) -> List[np.ndarray]:
        """Generate random obstacles.
        
        Returns:
            List of obstacle positions
        """
        num_obstacles = np.random.randint(2, 6)
        obstacles = []
        
        for _ in range(num_obstacles):
            while True:
                obstacle = np.random.uniform(0, self.grid_size[0], 2)
                # Ensure obstacle is not too close to start or target
                if (euclidean_distance(obstacle, self.robot_position) > 1.0 and
                    euclidean_distance(obstacle, self.target_position) > 1.0):
                    obstacles.append(obstacle)
                    break
        
        return obstacles
    
    def _calculate_reward(
        self, prev_position: np.ndarray, prev_distance: float
    ) -> float:
        """Calculate reward for the current step.
        
        Args:
            prev_position: Previous robot position
            prev_distance: Previous distance to target
            
        Returns:
            Reward value
        """
        current_distance = euclidean_distance(self.robot_position, self.target_position)
        
        # Distance-based reward
        distance_reward = (prev_distance - current_distance) * 10.0
        
        # Goal reward
        if current_distance < 0.5:
            return 100.0
        
        # Collision penalty
        collision_penalty = self._check_collision() * -50.0
        
        # Boundary penalty
        boundary_penalty = self._check_boundary_violation() * -10.0
        
        # Step penalty
        step_penalty = -0.1
        
        return distance_reward + collision_penalty + boundary_penalty + step_penalty
    
    def _check_collision(self) -> bool:
        """Check if robot collides with obstacles.
        
        Returns:
            True if collision detected
        """
        robot_radius = 0.3
        obstacle_radius = 0.2
        
        for obstacle in self.obstacles:
            if euclidean_distance(self.robot_position, obstacle) < robot_radius + obstacle_radius:
                return True
        return False
    
    def _check_boundary_violation(self) -> bool:
        """Check if robot violates boundaries.
        
        Returns:
            True if boundary violation detected
        """
        margin = 0.5
        return (self.robot_position[0] < margin or 
                self.robot_position[0] > self.grid_size[0] - margin or
                self.robot_position[1] < margin or 
                self.robot_position[1] > self.grid_size[1] - margin)
    
    def _is_terminated(self) -> bool:
        """Check if episode is terminated.
        
        Returns:
            True if episode should terminate
        """
        return (euclidean_distance(self.robot_position, self.target_position) < 0.5 or
                self._check_collision())
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation.
        
        Returns:
            Observation vector
        """
        # Robot state
        robot_state = np.array([
            self.robot_position[0] / self.grid_size[0],
            self.robot_position[1] / self.grid_size[1],
            normalize_angle(self.robot_orientation) / np.pi
        ])
        
        # Target relative position
        target_relative = (self.target_position - self.robot_position) / self.grid_size[0]
        
        # Distance to target
        distance_to_target = euclidean_distance(self.robot_position, self.target_position) / self.grid_size[0]
        
        # Obstacle distances (up to 5 closest)
        obstacle_distances = np.zeros(5)
        if self.obstacles:
            distances = [euclidean_distance(self.robot_position, obs) for obs in self.obstacles]
            distances.sort()
            obstacle_distances[:len(distances)] = distances[:5]
            obstacle_distances /= self.grid_size[0]  # Normalize
        
        return np.concatenate([
            robot_state,
            target_relative,
            [distance_to_target],
            obstacle_distances
        ])
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information.
        
        Returns:
            Info dictionary
        """
        return {
            'robot_position': self.robot_position.copy(),
            'robot_orientation': self.robot_orientation,
            'target_position': self.target_position.copy(),
            'distance_to_target': euclidean_distance(self.robot_position, self.target_position),
            'step_count': self.step_count,
            'collision': self._check_collision(),
            'boundary_violation': self._check_boundary_violation()
        }
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment.
        
        Returns:
            Rendered image if render_mode is 'rgb_array', None otherwise
        """
        if self.render_mode == 'rgb_array':
            return self._render_rgb_array()
        elif self.render_mode == 'human':
            self._render_human()
        return None
    
    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array.
        
        Returns:
            RGB image array
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Draw grid
        ax.set_xlim(0, self.grid_size[0])
        ax.set_ylim(0, self.grid_size[1])
        ax.grid(True, alpha=0.3)
        
        # Draw obstacles
        for obstacle in self.obstacles:
            circle = patches.Circle(obstacle, 0.2, color='red', alpha=0.7)
            ax.add_patch(circle)
        
        # Draw target
        target_circle = patches.Circle(self.target_position, 0.3, color='green', alpha=0.7)
        ax.add_patch(target_circle)
        
        # Draw robot
        robot_circle = patches.Circle(self.robot_position, 0.2, color='blue', alpha=0.8)
        ax.add_patch(robot_circle)
        
        # Draw robot orientation
        dx = 0.3 * np.cos(self.robot_orientation)
        dy = 0.3 * np.sin(self.robot_orientation)
        ax.arrow(self.robot_position[0], self.robot_position[1], dx, dy,
                head_width=0.1, head_length=0.1, fc='blue', ec='blue')
        
        ax.set_title(f"Step: {self.step_count}")
        ax.set_aspect('equal')
        
        # Convert to RGB array
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return buf
    
    def _render_human(self) -> None:
        """Render environment for human viewing."""
        img = self._render_rgb_array()
        plt.figure(figsize=(8, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Embodied AI Navigation - Step {self.step_count}")
        plt.show()


class DiscreteNavigationEnv(BaseNavigationEnv):
    """Discrete action navigation environment."""
    
    def __init__(self, **kwargs):
        """Initialize discrete navigation environment."""
        super().__init__(**kwargs)
    
    def _get_action_space(self) -> spaces.Space:
        """Get discrete action space."""
        return spaces.Discrete(4)  # 0: up, 1: down, 2: left, 3: right
    
    def _get_observation_space(self) -> spaces.Space:
        """Get observation space."""
        return spaces.Box(
            low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32
        )
    
    def _step_physics(self, action: int) -> None:
        """Step physics with discrete action.
        
        Args:
            action: Discrete action (0-3)
        """
        step_size = 0.5
        
        if action == 0:  # Up
            self.robot_position[1] += step_size
            self.robot_orientation = np.pi / 2
        elif action == 1:  # Down
            self.robot_position[1] -= step_size
            self.robot_orientation = -np.pi / 2
        elif action == 2:  # Left
            self.robot_position[0] -= step_size
            self.robot_orientation = np.pi
        elif action == 3:  # Right
            self.robot_position[0] += step_size
            self.robot_orientation = 0


class ContinuousNavigationEnv(BaseNavigationEnv):
    """Continuous action navigation environment."""
    
    def __init__(self, **kwargs):
        """Initialize continuous navigation environment."""
        super().__init__(**kwargs)
    
    def _get_action_space(self) -> spaces.Space:
        """Get continuous action space."""
        return spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )  # [linear_velocity, angular_velocity]
    
    def _get_observation_space(self) -> spaces.Space:
        """Get observation space."""
        return spaces.Box(
            low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32
        )
    
    def _step_physics(self, action: np.ndarray) -> None:
        """Step physics with continuous action.
        
        Args:
            action: Continuous action [linear_velocity, angular_velocity]
        """
        # Apply safety limits
        linear_vel = np.clip(action[0], -self.safety_limits.max_velocity, self.safety_limits.max_velocity)
        angular_vel = np.clip(action[1], -self.safety_limits.max_velocity, self.safety_limits.max_velocity)
        
        # Update orientation
        self.robot_orientation += angular_vel * 0.1
        self.robot_orientation = normalize_angle(self.robot_orientation)
        
        # Update position
        dx = linear_vel * np.cos(self.robot_orientation) * 0.1
        dy = linear_vel * np.sin(self.robot_orientation) * 0.1
        
        self.robot_position[0] += dx
        self.robot_position[1] += dy


def make_navigation_env(
    env_type: str = "discrete",
    **kwargs
) -> BaseNavigationEnv:
    """Create a navigation environment.
    
    Args:
        env_type: Type of environment ('discrete' or 'continuous')
        **kwargs: Additional arguments for environment
        
    Returns:
        Navigation environment instance
    """
    if env_type == "discrete":
        return DiscreteNavigationEnv(**kwargs)
    elif env_type == "continuous":
        return ContinuousNavigationEnv(**kwargs)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")
