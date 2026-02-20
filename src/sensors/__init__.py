"""Sensor simulation and data processing for embodied AI."""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class SensorConfig:
    """Configuration for sensor parameters."""
    resolution: Tuple[int, int] = (640, 480)
    fov: float = 60.0  # Field of view in degrees
    max_range: float = 10.0  # Maximum range in meters
    min_range: float = 0.1  # Minimum range in meters
    noise_std: float = 0.01  # Standard deviation of noise
    update_rate: float = 30.0  # Update rate in Hz


class BaseSensor(ABC):
    """Base class for all sensors."""
    
    def __init__(self, config: SensorConfig, name: str = "sensor"):
        """Initialize sensor.
        
        Args:
            config: Sensor configuration
            name: Sensor name
        """
        self.config = config
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{name}")
        
        # Sensor state
        self.position = np.array([0.0, 0.0, 0.0])
        self.orientation = np.array([0.0, 0.0, 0.0])  # Roll, pitch, yaw
        self.enabled = True
    
    @abstractmethod
    def get_reading(self, robot_position: np.ndarray, robot_orientation: float) -> Any:
        """Get sensor reading.
        
        Args:
            robot_position: Robot position [x, y, z]
            robot_orientation: Robot orientation in radians
            
        Returns:
            Sensor reading
        """
        pass
    
    def set_pose(self, position: np.ndarray, orientation: np.ndarray) -> None:
        """Set sensor pose.
        
        Args:
            position: Sensor position
            orientation: Sensor orientation (roll, pitch, yaw)
        """
        self.position = position.copy()
        self.orientation = orientation.copy()
    
    def add_noise(self, reading: np.ndarray) -> np.ndarray:
        """Add noise to sensor reading.
        
        Args:
            reading: Clean sensor reading
            
        Returns:
            Noisy sensor reading
        """
        if self.config.noise_std > 0:
            noise = np.random.normal(0, self.config.noise_std, reading.shape)
            return reading + noise
        return reading


class LiDARSensor(BaseSensor):
    """LiDAR sensor simulation."""
    
    def __init__(self, config: Optional[SensorConfig] = None):
        """Initialize LiDAR sensor.
        
        Args:
            config: LiDAR configuration
        """
        if config is None:
            config = SensorConfig()
            config.max_range = 10.0
            config.min_range = 0.1
            config.noise_std = 0.02
        
        super().__init__(config, "lidar")
        
        # LiDAR parameters
        self.num_beams = 360
        self.beam_angles = np.linspace(0, 2 * np.pi, self.num_beams, endpoint=False)
    
    def get_reading(self, robot_position: np.ndarray, robot_orientation: float) -> np.ndarray:
        """Get LiDAR reading.
        
        Args:
            robot_position: Robot position [x, y]
            robot_orientation: Robot orientation in radians
            
        Returns:
            Array of range measurements
        """
        if not self.enabled:
            return np.zeros(self.num_beams)
        
        ranges = np.zeros(self.num_beams)
        
        # Simple ray casting simulation
        for i, angle in enumerate(self.beam_angles):
            beam_angle = angle + robot_orientation
            
            # Cast ray
            ray_end = robot_position + self.config.max_range * np.array([
                np.cos(beam_angle),
                np.sin(beam_angle)
            ])
            
            # Simple distance calculation (in real implementation, would check obstacles)
            distance = np.linalg.norm(ray_end - robot_position)
            
            # Add some randomness for obstacles
            if np.random.random() < 0.1:  # 10% chance of obstacle
                distance *= np.random.uniform(0.3, 0.8)
            
            ranges[i] = np.clip(distance, self.config.min_range, self.config.max_range)
        
        return self.add_noise(ranges)
    
    def visualize_reading(self, ranges: np.ndarray, robot_position: np.ndarray, robot_orientation: float) -> np.ndarray:
        """Visualize LiDAR reading.
        
        Args:
            ranges: Range measurements
            robot_position: Robot position
            robot_orientation: Robot orientation
            
        Returns:
            Visualization image
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot robot
        ax.plot(robot_position[0], robot_position[1], 'bo', markersize=10, label='Robot')
        
        # Plot LiDAR beams
        for i, (angle, range_val) in enumerate(zip(self.beam_angles, ranges)):
            beam_angle = angle + robot_orientation
            end_point = robot_position + range_val * np.array([
                np.cos(beam_angle),
                np.sin(beam_angle)
            ])
            
            ax.plot([robot_position[0], end_point[0]], 
                   [robot_position[1], end_point[1]], 
                   'r-', alpha=0.3, linewidth=0.5)
        
        ax.set_xlim(robot_position[0] - self.config.max_range, robot_position[0] + self.config.max_range)
        ax.set_ylim(robot_position[1] - self.config.max_range, robot_position[1] + self.config.max_range)
        ax.set_aspect('equal')
        ax.grid(True)
        ax.set_title(f"LiDAR Reading - {self.name}")
        ax.legend()
        
        # Convert to image
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return img


class CameraSensor(BaseSensor):
    """Camera sensor simulation."""
    
    def __init__(self, config: Optional[SensorConfig] = None):
        """Initialize camera sensor.
        
        Args:
            config: Camera configuration
        """
        if config is None:
            config = SensorConfig()
            config.resolution = (640, 480)
            config.fov = 60.0
        
        super().__init__(config, "camera")
        
        # Camera parameters
        self.focal_length = self.config.resolution[0] / (2 * np.tan(np.radians(self.config.fov) / 2))
        self.intrinsic_matrix = np.array([
            [self.focal_length, 0, self.config.resolution[0] / 2],
            [0, self.focal_length, self.config.resolution[1] / 2],
            [0, 0, 1]
        ])
    
    def get_reading(self, robot_position: np.ndarray, robot_orientation: float) -> np.ndarray:
        """Get camera reading (simulated image).
        
        Args:
            robot_position: Robot position [x, y]
            robot_orientation: Robot orientation in radians
            
        Returns:
            Simulated camera image
        """
        if not self.enabled:
            return np.zeros((*self.config.resolution[::-1], 3), dtype=np.uint8)
        
        # Create a simple simulated image
        img = np.zeros((*self.config.resolution[::-1], 3), dtype=np.uint8)
        
        # Add some visual elements based on robot state
        height, width = img.shape[:2]
        
        # Draw horizon line
        horizon_y = height // 2
        cv2.line(img, (0, horizon_y), (width, horizon_y), (100, 100, 100), 2)
        
        # Draw some simulated objects
        # Target (green circle)
        target_x = int(width * 0.7)
        target_y = int(height * 0.3)
        cv2.circle(img, (target_x, target_y), 20, (0, 255, 0), -1)
        
        # Obstacles (red rectangles)
        for i in range(3):
            obs_x = int(width * (0.2 + i * 0.2))
            obs_y = int(height * 0.6)
            cv2.rectangle(img, (obs_x - 15, obs_y - 15), (obs_x + 15, obs_y + 15), (0, 0, 255), -1)
        
        # Add some noise
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img
    
    def detect_features(self, img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect features in image.
        
        Args:
            img: Input image
            
        Returns:
            List of detected feature points
        """
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect corners using Harris corner detection
        corners = cv2.cornerHarris(gray, 2, 3, 0.04)
        corners = cv2.dilate(corners, None)
        
        # Find corner coordinates
        feature_points = []
        for y in range(corners.shape[0]):
            for x in range(corners.shape[1]):
                if corners[y, x] > 0.01 * corners.max():
                    feature_points.append((x, y))
        
        return feature_points


class IMUSensor(BaseSensor):
    """IMU sensor simulation."""
    
    def __init__(self, config: Optional[SensorConfig] = None):
        """Initialize IMU sensor.
        
        Args:
            config: IMU configuration
        """
        if config is None:
            config = SensorConfig()
            config.noise_std = 0.01
            config.update_rate = 100.0
        
        super().__init__(config, "imu")
        
        # IMU state
        self.linear_acceleration = np.array([0.0, 0.0, 0.0])
        self.angular_velocity = np.array([0.0, 0.0, 0.0])
        self.orientation = np.array([0.0, 0.0, 0.0])  # Roll, pitch, yaw
    
    def get_reading(self, robot_position: np.ndarray, robot_orientation: float) -> Dict[str, np.ndarray]:
        """Get IMU reading.
        
        Args:
            robot_position: Robot position [x, y]
            robot_orientation: Robot orientation in radians
            
        Returns:
            Dictionary with IMU measurements
        """
        if not self.enabled:
            return {
                'linear_acceleration': np.zeros(3),
                'angular_velocity': np.zeros(3),
                'orientation': np.zeros(3)
            }
        
        # Simulate IMU readings based on robot motion
        # Linear acceleration (simplified)
        self.linear_acceleration = np.array([0.0, 0.0, -9.81])  # Gravity
        
        # Angular velocity (simplified)
        self.angular_velocity = np.array([0.0, 0.0, 0.0])
        
        # Orientation
        self.orientation = np.array([0.0, 0.0, robot_orientation])
        
        return {
            'linear_acceleration': self.add_noise(self.linear_acceleration),
            'angular_velocity': self.add_noise(self.angular_velocity),
            'orientation': self.add_noise(self.orientation)
        }


class SensorSuite:
    """Collection of sensors for robot perception."""
    
    def __init__(self):
        """Initialize sensor suite."""
        self.sensors: Dict[str, BaseSensor] = {}
        self.logger = logging.getLogger(__name__)
    
    def add_sensor(self, name: str, sensor: BaseSensor) -> None:
        """Add sensor to suite.
        
        Args:
            name: Sensor name
            sensor: Sensor instance
        """
        self.sensors[name] = sensor
        self.logger.info(f"Added sensor: {name}")
    
    def get_all_readings(self, robot_position: np.ndarray, robot_orientation: float) -> Dict[str, Any]:
        """Get readings from all sensors.
        
        Args:
            robot_position: Robot position
            robot_orientation: Robot orientation
            
        Returns:
            Dictionary of sensor readings
        """
        readings = {}
        
        for name, sensor in self.sensors.items():
            if sensor.enabled:
                readings[name] = sensor.get_reading(robot_position, robot_orientation)
        
        return readings
    
    def enable_sensor(self, name: str) -> None:
        """Enable sensor.
        
        Args:
            name: Sensor name
        """
        if name in self.sensors:
            self.sensors[name].enabled = True
            self.logger.info(f"Enabled sensor: {name}")
    
    def disable_sensor(self, name: str) -> None:
        """Disable sensor.
        
        Args:
            name: Sensor name
        """
        if name in self.sensors:
            self.sensors[name].enabled = False
            self.logger.info(f"Disabled sensor: {name}")


def create_default_sensor_suite() -> SensorSuite:
    """Create a default sensor suite.
    
    Returns:
        Sensor suite with common sensors
    """
    suite = SensorSuite()
    
    # Add LiDAR
    lidar = LiDARSensor()
    suite.add_sensor("lidar", lidar)
    
    # Add camera
    camera = CameraSensor()
    suite.add_sensor("camera", camera)
    
    # Add IMU
    imu = IMUSensor()
    suite.add_sensor("imu", imu)
    
    return suite
