"""Utility functions and classes for the embodied AI system."""

import random
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import os
from pathlib import Path


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        
    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/embodied_ai.log')
        ]
    )
    return logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Set PyTorch to deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device for computation.
    
    Returns:
        PyTorch device (CUDA, MPS, or CPU)
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class Config:
    """Configuration management class."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize configuration.
        
        Args:
            config_dict: Dictionary containing configuration parameters
        """
        self.config = config_dict or {}
        
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def update(self, other: Dict[str, Any]) -> None:
        """Update configuration with another dictionary.
        
        Args:
            other: Dictionary to merge into configuration
        """
        self.config.update(other)


class SafetyLimits:
    """Safety limits and constraints for robot operations."""
    
    def __init__(
        self,
        max_velocity: float = 1.0,
        max_acceleration: float = 2.0,
        max_jerk: float = 5.0,
        max_force: float = 100.0,
        max_torque: float = 50.0,
        emergency_stop_distance: float = 0.5
    ):
        """Initialize safety limits.
        
        Args:
            max_velocity: Maximum velocity in m/s
            max_acceleration: Maximum acceleration in m/s²
            max_jerk: Maximum jerk in m/s³
            max_force: Maximum force in N
            max_torque: Maximum torque in Nm
            emergency_stop_distance: Distance threshold for emergency stop in m
        """
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.max_jerk = max_jerk
        self.max_force = max_force
        self.max_torque = max_torque
        self.emergency_stop_distance = emergency_stop_distance
    
    def check_velocity_limit(self, velocity: Union[float, np.ndarray]) -> bool:
        """Check if velocity is within limits.
        
        Args:
            velocity: Velocity value(s) to check
            
        Returns:
            True if within limits, False otherwise
        """
        if isinstance(velocity, np.ndarray):
            return np.all(np.abs(velocity) <= self.max_velocity)
        return abs(velocity) <= self.max_velocity
    
    def check_acceleration_limit(self, acceleration: Union[float, np.ndarray]) -> bool:
        """Check if acceleration is within limits.
        
        Args:
            acceleration: Acceleration value(s) to check
            
        Returns:
            True if within limits, False otherwise
        """
        if isinstance(acceleration, np.ndarray):
            return np.all(np.abs(acceleration) <= self.max_acceleration)
        return abs(acceleration) <= self.max_acceleration
    
    def check_force_limit(self, force: Union[float, np.ndarray]) -> bool:
        """Check if force is within limits.
        
        Args:
            force: Force value(s) to check
            
        Returns:
            True if within limits, False otherwise
        """
        if isinstance(force, np.ndarray):
            return np.all(np.abs(force) <= self.max_force)
        return abs(force) <= self.max_force
    
    def check_torque_limit(self, torque: Union[float, np.ndarray]) -> bool:
        """Check if torque is within limits.
        
        Args:
            torque: Torque value(s) to check
            
        Returns:
            True if within limits, False otherwise
        """
        if isinstance(torque, np.ndarray):
            return np.all(np.abs(torque) <= self.max_torque)
        return abs(torque) <= self.max_torque


class MetricsTracker:
    """Track and compute various performance metrics."""
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics: Dict[str, List[float]] = {}
        self.episode_data: Dict[str, List[Any]] = {}
    
    def add_metric(self, name: str, value: float) -> None:
        """Add a metric value.
        
        Args:
            name: Metric name
            value: Metric value
        """
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)
    
    def add_episode_data(self, name: str, data: Any) -> None:
        """Add episode data.
        
        Args:
            name: Data name
            data: Data to store
        """
        if name not in self.episode_data:
            self.episode_data[name] = []
        self.episode_data[name].append(data)
    
    def get_statistics(self, metric_name: str) -> Dict[str, float]:
        """Get statistics for a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            Dictionary with mean, std, min, max
        """
        if metric_name not in self.metrics:
            return {}
        
        values = self.metrics[metric_name]
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'count': len(values)
        }
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics.clear()
        self.episode_data.clear()


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π].
    
    Args:
        angle: Input angle in radians
        
    Returns:
        Normalized angle in [-π, π]
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


def euclidean_distance(pos1: np.ndarray, pos2: np.ndarray) -> float:
    """Calculate Euclidean distance between two positions.
    
    Args:
        pos1: First position
        pos2: Second position
        
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(pos1 - pos2)


def create_directory_structure(base_path: str) -> None:
    """Create necessary directory structure.
    
    Args:
        base_path: Base path for the project
    """
    directories = [
        'logs',
        'data',
        'models',
        'checkpoints',
        'assets',
        'assets/generated',
        'assets/visualizations',
        'config',
        'launch',
        'robots/urdf',
        'robots/config',
        'tests',
        'notebooks',
        'scripts'
    ]
    
    for directory in directories:
        Path(base_path) / directory
        os.makedirs(Path(base_path) / directory, exist_ok=True)


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        """Initialize timer.
        
        Args:
            name: Name of the operation being timed
        """
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        """Start timing."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End timing and print duration."""
        if self.start_time is not None:
            duration = time.time() - self.start_time
            print(f"{self.name} took {duration:.4f} seconds")


# Import time module for Timer
import time
