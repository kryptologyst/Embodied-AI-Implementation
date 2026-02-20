"""Control algorithms for embodied AI systems."""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ControlConfig:
    """Configuration for control parameters."""
    max_velocity: float = 1.0
    max_acceleration: float = 2.0
    max_jerk: float = 5.0
    control_frequency: float = 100.0  # Hz
    safety_margin: float = 0.5


class BaseController(ABC):
    """Base class for all controllers."""
    
    def __init__(self, config: ControlConfig, name: str = "controller"):
        """Initialize controller.
        
        Args:
            config: Controller configuration
            name: Controller name
        """
        self.config = config
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{name}")
        
        # Controller state
        self.enabled = True
        self.last_command = np.array([0.0, 0.0])  # [linear_vel, angular_vel]
    
    @abstractmethod
    def compute_command(
        self, 
        current_state: np.ndarray, 
        target_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """Compute control command.
        
        Args:
            current_state: Current robot state [x, y, theta]
            target_state: Target robot state [x, y, theta]
            dt: Time step
            
        Returns:
            Control command [linear_velocity, angular_velocity]
        """
        pass
    
    def apply_safety_limits(self, command: np.ndarray) -> np.ndarray:
        """Apply safety limits to control command.
        
        Args:
            command: Raw control command
            
        Returns:
            Limited control command
        """
        # Limit linear velocity
        command[0] = np.clip(command[0], -self.config.max_velocity, self.config.max_velocity)
        
        # Limit angular velocity
        command[1] = np.clip(command[1], -self.config.max_velocity, self.config.max_velocity)
        
        return command


class PIDController(BaseController):
    """PID controller for robot navigation."""
    
    def __init__(
        self, 
        config: Optional[ControlConfig] = None,
        kp_linear: float = 1.0,
        ki_linear: float = 0.0,
        kd_linear: float = 0.1,
        kp_angular: float = 2.0,
        ki_angular: float = 0.0,
        kd_angular: float = 0.1
    ):
        """Initialize PID controller.
        
        Args:
            config: Controller configuration
            kp_linear: Proportional gain for linear control
            ki_linear: Integral gain for linear control
            kd_linear: Derivative gain for linear control
            kp_angular: Proportional gain for angular control
            ki_angular: Integral gain for angular control
            kd_angular: Derivative gain for angular control
        """
        if config is None:
            config = ControlConfig()
        
        super().__init__(config, "pid")
        
        # PID gains
        self.kp_linear = kp_linear
        self.ki_linear = ki_linear
        self.kd_linear = kd_linear
        self.kp_angular = kp_angular
        self.ki_angular = ki_angular
        self.kd_angular = kd_angular
        
        # PID state
        self.prev_error_linear = 0.0
        self.integral_linear = 0.0
        self.prev_error_angular = 0.0
        self.integral_angular = 0.0
    
    def compute_command(
        self, 
        current_state: np.ndarray, 
        target_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """Compute PID control command.
        
        Args:
            current_state: Current robot state [x, y, theta]
            target_state: Target robot state [x, y, theta]
            dt: Time step
            
        Returns:
            Control command [linear_velocity, angular_velocity]
        """
        if not self.enabled:
            return np.array([0.0, 0.0])
        
        # Calculate errors
        error_pos = target_state[:2] - current_state[:2]
        error_distance = np.linalg.norm(error_pos)
        
        # Calculate desired heading
        if error_distance > 0.1:
            desired_heading = np.arctan2(error_pos[1], error_pos[0])
        else:
            desired_heading = target_state[2]
        
        error_heading = self._normalize_angle(desired_heading - current_state[2])
        
        # Linear PID control
        self.integral_linear += error_distance * dt
        derivative_linear = (error_distance - self.prev_error_linear) / dt
        
        linear_velocity = (self.kp_linear * error_distance + 
                          self.ki_linear * self.integral_linear + 
                          self.kd_linear * derivative_linear)
        
        # Angular PID control
        self.integral_angular += error_heading * dt
        derivative_angular = (error_heading - self.prev_error_angular) / dt
        
        angular_velocity = (self.kp_angular * error_heading + 
                           self.ki_angular * self.integral_angular + 
                           self.kd_angular * derivative_angular)
        
        # Update previous errors
        self.prev_error_linear = error_distance
        self.prev_error_angular = error_heading
        
        command = np.array([linear_velocity, angular_velocity])
        return self.apply_safety_limits(command)
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π].
        
        Args:
            angle: Input angle in radians
            
        Returns:
            Normalized angle
        """
        return np.arctan2(np.sin(angle), np.cos(angle))
    
    def reset(self) -> None:
        """Reset PID controller state."""
        self.prev_error_linear = 0.0
        self.integral_linear = 0.0
        self.prev_error_angular = 0.0
        self.integral_angular = 0.0


class PurePursuitController(BaseController):
    """Pure pursuit controller for path following."""
    
    def __init__(
        self, 
        config: Optional[ControlConfig] = None,
        lookahead_distance: float = 1.0,
        max_steering_angle: float = np.pi / 4
    ):
        """Initialize pure pursuit controller.
        
        Args:
            config: Controller configuration
            lookahead_distance: Lookahead distance for pursuit
            max_steering_angle: Maximum steering angle
        """
        if config is None:
            config = ControlConfig()
        
        super().__init__(config, "pure_pursuit")
        
        self.lookahead_distance = lookahead_distance
        self.max_steering_angle = max_steering_angle
    
    def compute_command(
        self, 
        current_state: np.ndarray, 
        target_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """Compute pure pursuit control command.
        
        Args:
            current_state: Current robot state [x, y, theta]
            target_state: Target robot state [x, y, theta]
            dt: Time step
            
        Returns:
            Control command [linear_velocity, angular_velocity]
        """
        if not self.enabled:
            return np.array([0.0, 0.0])
        
        # Calculate distance to target
        distance_to_target = np.linalg.norm(target_state[:2] - current_state[:2])
        
        # Calculate desired heading to target
        desired_heading = np.arctan2(
            target_state[1] - current_state[1],
            target_state[0] - current_state[0]
        )
        
        # Calculate heading error
        heading_error = self._normalize_angle(desired_heading - current_state[2])
        
        # Pure pursuit steering
        if distance_to_target > self.lookahead_distance:
            # Use lookahead distance
            steering_angle = np.arctan2(
                2 * self.lookahead_distance * np.sin(heading_error),
                distance_to_target
            )
        else:
            # Direct steering to target
            steering_angle = heading_error
        
        # Limit steering angle
        steering_angle = np.clip(steering_angle, -self.max_steering_angle, self.max_steering_angle)
        
        # Calculate velocities
        linear_velocity = min(self.config.max_velocity, distance_to_target * 2.0)
        angular_velocity = steering_angle * linear_velocity / self.lookahead_distance
        
        command = np.array([linear_velocity, angular_velocity])
        return self.apply_safety_limits(command)
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π].
        
        Args:
            angle: Input angle in radians
            
        Returns:
            Normalized angle
        """
        return np.arctan2(np.sin(angle), np.cos(angle))


class MPCController(BaseController):
    """Model Predictive Control for robot navigation."""
    
    def __init__(
        self, 
        config: Optional[ControlConfig] = None,
        horizon: int = 10,
        dt: float = 0.1
    ):
        """Initialize MPC controller.
        
        Args:
            config: Controller configuration
            horizon: Prediction horizon
            dt: Time step
        """
        if config is None:
            config = ControlConfig()
        
        super().__init__(config, "mpc")
        
        self.horizon = horizon
        self.dt = dt
        
        # MPC weights
        self.Q = np.diag([1.0, 1.0, 0.1])  # State weights
        self.R = np.diag([0.1, 0.1])  # Control weights
        
        # State and control bounds
        self.state_bounds = np.array([[-10, 10], [-10, 10], [-np.pi, np.pi]])
        self.control_bounds = np.array([[-self.config.max_velocity, self.config.max_velocity],
                                      [-self.config.max_velocity, self.config.max_velocity]])
    
    def compute_command(
        self, 
        current_state: np.ndarray, 
        target_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """Compute MPC control command.
        
        Args:
            current_state: Current robot state [x, y, theta]
            target_state: Target robot state [x, y, theta]
            dt: Time step
            
        Returns:
            Control command [linear_velocity, angular_velocity]
        """
        if not self.enabled:
            return np.array([0.0, 0.0])
        
        # Simplified MPC implementation
        # In practice, this would use an optimization solver like CasADi
        
        # Calculate error
        error = target_state - current_state
        error[2] = self._normalize_angle(error[2])
        
        # Simple proportional control as MPC approximation
        kp = 2.0
        linear_velocity = kp * np.linalg.norm(error[:2])
        angular_velocity = kp * error[2]
        
        command = np.array([linear_velocity, angular_velocity])
        return self.apply_safety_limits(command)
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π].
        
        Args:
            angle: Input angle in radians
            
        Returns:
            Normalized angle
        """
        return np.arctan2(np.sin(angle), np.cos(angle))


class ControllerManager:
    """Manager for multiple controllers."""
    
    def __init__(self):
        """Initialize controller manager."""
        self.controllers: Dict[str, BaseController] = {}
        self.active_controller: Optional[str] = None
        self.logger = logging.getLogger(__name__)
    
    def add_controller(self, name: str, controller: BaseController) -> None:
        """Add controller to manager.
        
        Args:
            name: Controller name
            controller: Controller instance
        """
        self.controllers[name] = controller
        self.logger.info(f"Added controller: {name}")
    
    def set_active_controller(self, name: str) -> None:
        """Set active controller.
        
        Args:
            name: Controller name
        """
        if name in self.controllers:
            self.active_controller = name
            self.logger.info(f"Set active controller: {name}")
        else:
            self.logger.warning(f"Controller {name} not found")
    
    def compute_command(
        self, 
        current_state: np.ndarray, 
        target_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """Compute control command using active controller.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            dt: Time step
            
        Returns:
            Control command
        """
        if self.active_controller and self.active_controller in self.controllers:
            controller = self.controllers[self.active_controller]
            return controller.compute_command(current_state, target_state, dt)
        else:
            self.logger.warning("No active controller set")
            return np.array([0.0, 0.0])
    
    def enable_controller(self, name: str) -> None:
        """Enable controller.
        
        Args:
            name: Controller name
        """
        if name in self.controllers:
            self.controllers[name].enabled = True
            self.logger.info(f"Enabled controller: {name}")
    
    def disable_controller(self, name: str) -> None:
        """Disable controller.
        
        Args:
            name: Controller name
        """
        if name in self.controllers:
            self.controllers[name].enabled = False
            self.logger.info(f"Disabled controller: {name}")


def create_default_controller_manager() -> ControllerManager:
    """Create a default controller manager.
    
    Returns:
        Controller manager with common controllers
    """
    manager = ControllerManager()
    
    # Add PID controller
    pid_controller = PIDController()
    manager.add_controller("pid", pid_controller)
    
    # Add pure pursuit controller
    pure_pursuit = PurePursuitController()
    manager.add_controller("pure_pursuit", pure_pursuit)
    
    # Add MPC controller
    mpc_controller = MPCController()
    manager.add_controller("mpc", mpc_controller)
    
    # Set PID as default
    manager.set_active_controller("pid")
    
    return manager
