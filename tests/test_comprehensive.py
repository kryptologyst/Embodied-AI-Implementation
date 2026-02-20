#!/usr/bin/env python3
"""Comprehensive test suite for embodied AI implementation."""

import pytest
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from environments import make_navigation_env, DiscreteNavigationEnv, ContinuousNavigationEnv
from algorithms import create_agent, QLearningAgent, PPOAgent, SACAgent
from sensors import LiDARSensor, CameraSensor, IMUSensor, create_default_sensor_suite
from controllers import PIDController, PurePursuitController, MPCController
from evaluation import MetricsCalculator, Leaderboard, EvaluationMetrics
from utils import set_seed, get_device, SafetyLimits, Config


class TestEnvironments:
    """Test environment implementations."""
    
    def test_discrete_environment_creation(self):
        """Test discrete environment creation."""
        env = make_navigation_env(env_type="discrete", grid_size=(5, 5))
        assert env is not None
        assert env.action_space.n == 4
        assert env.observation_space.shape[0] == 11
    
    def test_continuous_environment_creation(self):
        """Test continuous environment creation."""
        env = make_navigation_env(env_type="continuous", grid_size=(5, 5))
        assert env is not None
        assert env.action_space.shape[0] == 2
        assert env.observation_space.shape[0] == 11
    
    def test_environment_reset(self):
        """Test environment reset."""
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3))
        state, info = env.reset()
        
        assert state is not None
        assert len(state) == 11
        assert 'robot_position' in info
        assert 'target_position' in info
    
    def test_environment_step(self):
        """Test environment step."""
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3))
        state, _ = env.reset()
        
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        
        assert next_state is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_environment_render(self):
        """Test environment rendering."""
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3), render_mode='rgb_array')
        state, _ = env.reset()
        
        img = env.render()
        assert img is not None
        assert len(img.shape) == 3  # RGB image


class TestAlgorithms:
    """Test RL algorithm implementations."""
    
    def test_qlearning_agent_creation(self):
        """Test Q-learning agent creation."""
        agent = QLearningAgent(state_dim=100, action_dim=4)
        assert agent is not None
        assert agent.q_table.shape == (100, 4)
    
    def test_qlearning_action_selection(self):
        """Test Q-learning action selection."""
        agent = QLearningAgent(state_dim=100, action_dim=4)
        state = np.random.randint(0, 100)
        
        action = agent.select_action(state, training=True)
        assert 0 <= action < 4
    
    def test_qlearning_update(self):
        """Test Q-learning update."""
        agent = QLearningAgent(state_dim=100, action_dim=4)
        
        batch = {
            'states': np.array([0, 1, 2]),
            'actions': np.array([0, 1, 2]),
            'rewards': np.array([1.0, -1.0, 0.5]),
            'next_states': np.array([1, 2, 3])
        }
        
        metrics = agent.update(batch)
        assert 'avg_td_error' in metrics
        assert 'epsilon' in metrics
    
    def test_agent_creation_helper(self):
        """Test agent creation helper function."""
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3))
        
        agent = create_agent(algorithm="qlearning", env=env)
        assert agent is not None
        assert isinstance(agent, QLearningAgent)


class TestSensors:
    """Test sensor implementations."""
    
    def test_lidar_sensor(self):
        """Test LiDAR sensor."""
        lidar = LiDARSensor()
        assert lidar is not None
        assert lidar.num_beams == 360
        
        robot_pos = np.array([0.0, 0.0])
        robot_orientation = 0.0
        
        reading = lidar.get_reading(robot_pos, robot_orientation)
        assert reading is not None
        assert len(reading) == 360
        assert np.all(reading >= 0)
    
    def test_camera_sensor(self):
        """Test camera sensor."""
        camera = CameraSensor()
        assert camera is not None
        
        robot_pos = np.array([0.0, 0.0])
        robot_orientation = 0.0
        
        img = camera.get_reading(robot_pos, robot_orientation)
        assert img is not None
        assert len(img.shape) == 3  # RGB image
        assert img.shape[:2] == (480, 640)  # Height, width
    
    def test_imu_sensor(self):
        """Test IMU sensor."""
        imu = IMUSensor()
        assert imu is not None
        
        robot_pos = np.array([0.0, 0.0])
        robot_orientation = 0.0
        
        reading = imu.get_reading(robot_pos, robot_orientation)
        assert reading is not None
        assert 'linear_acceleration' in reading
        assert 'angular_velocity' in reading
        assert 'orientation' in reading
    
    def test_sensor_suite(self):
        """Test sensor suite."""
        suite = create_default_sensor_suite()
        assert suite is not None
        assert len(suite.sensors) == 3
        
        robot_pos = np.array([0.0, 0.0])
        robot_orientation = 0.0
        
        readings = suite.get_all_readings(robot_pos, robot_orientation)
        assert 'lidar' in readings
        assert 'camera' in readings
        assert 'imu' in readings


class TestControllers:
    """Test controller implementations."""
    
    def test_pid_controller(self):
        """Test PID controller."""
        controller = PIDController()
        assert controller is not None
        
        current_state = np.array([0.0, 0.0, 0.0])
        target_state = np.array([1.0, 1.0, 0.0])
        
        command = controller.compute_command(current_state, target_state)
        assert command is not None
        assert len(command) == 2
        assert np.all(np.abs(command) <= controller.config.max_velocity)
    
    def test_pure_pursuit_controller(self):
        """Test pure pursuit controller."""
        controller = PurePursuitController()
        assert controller is not None
        
        current_state = np.array([0.0, 0.0, 0.0])
        target_state = np.array([1.0, 1.0, 0.0])
        
        command = controller.compute_command(current_state, target_state)
        assert command is not None
        assert len(command) == 2
    
    def test_mpc_controller(self):
        """Test MPC controller."""
        controller = MPCController()
        assert controller is not None
        
        current_state = np.array([0.0, 0.0, 0.0])
        target_state = np.array([1.0, 1.0, 0.0])
        
        command = controller.compute_command(current_state, target_state)
        assert command is not None
        assert len(command) == 2


class TestEvaluation:
    """Test evaluation metrics and leaderboard."""
    
    def test_metrics_calculator(self):
        """Test metrics calculator."""
        calculator = MetricsCalculator()
        assert calculator is not None
        
        # Test navigation metrics
        trajectories = [
            [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
            [np.array([0.0, 0.0]), np.array([2.0, 2.0])]
        ]
        targets = [np.array([1.0, 1.0]), np.array([2.0, 2.0])]
        
        nav_metrics = calculator.calculate_navigation_metrics(trajectories, targets)
        assert 'success_rate' in nav_metrics
        assert 'collision_rate' in nav_metrics
        assert 'avg_path_length' in nav_metrics
    
    def test_leaderboard(self):
        """Test leaderboard functionality."""
        leaderboard = Leaderboard()
        assert leaderboard is not None
        
        # Create dummy metrics
        metrics = EvaluationMetrics(
            success_rate=0.8,
            collision_rate=0.1,
            avg_path_length=5.0,
            avg_time_to_goal=10.0,
            path_efficiency=0.9,
            avg_control_effort=2.0,
            avg_jerk=0.5,
            smoothness_score=0.8,
            sample_efficiency=100,
            convergence_rate=0.1,
            stability_score=0.9,
            safety_violations=0,
            emergency_stops=0,
            avg_reward=50.0,
            std_reward=10.0,
            min_reward=30.0,
            max_reward=70.0
        )
        
        leaderboard.add_result("test_algorithm", "test_env", metrics)
        assert len(leaderboard.results) == 1
        
        df = leaderboard.get_leaderboard()
        assert not df.empty
        assert len(df) == 1


class TestUtils:
    """Test utility functions."""
    
    def test_seed_setting(self):
        """Test random seed setting."""
        set_seed(42)
        # This is a basic test - in practice, you'd check that random numbers are deterministic
        assert True  # Placeholder
    
    def test_device_detection(self):
        """Test device detection."""
        device = get_device()
        assert device is not None
        assert hasattr(device, 'type')
    
    def test_safety_limits(self):
        """Test safety limits."""
        limits = SafetyLimits()
        assert limits.max_velocity > 0
        assert limits.max_acceleration > 0
        
        # Test velocity limit checking
        assert limits.check_velocity_limit(0.5)
        assert not limits.check_velocity_limit(2.0)
    
    def test_config(self):
        """Test configuration management."""
        config = Config()
        config.set("test.key", "value")
        
        value = config.get("test.key")
        assert value == "value"
        
        default_value = config.get("nonexistent.key", "default")
        assert default_value == "default"


class TestIntegration:
    """Integration tests."""
    
    def test_full_training_loop(self):
        """Test complete training loop."""
        # Set seed for reproducibility
        set_seed(42)
        
        # Create environment
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3), max_steps=10)
        
        # Create agent
        agent = create_agent(algorithm="qlearning", env=env)
        
        # Run a few training episodes
        episode_rewards = []
        for episode in range(5):
            state, _ = env.reset()
            total_reward = 0
            
            done = False
            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                total_reward += reward
                
                # Update agent
                if hasattr(agent, 'update'):
                    batch = {
                        'states': np.array([state]),
                        'actions': np.array([action]),
                        'rewards': np.array([reward]),
                        'next_states': np.array([next_state])
                    }
                    agent.update(batch)
                
                state = next_state
                done = terminated or truncated
            
            episode_rewards.append(total_reward)
        
        # Check that training completed
        assert len(episode_rewards) == 5
        assert all(isinstance(r, (int, float)) for r in episode_rewards)
    
    def test_sensor_integration(self):
        """Test sensor integration with environment."""
        # Create environment
        env = make_navigation_env(env_type="continuous", grid_size=(5, 5))
        
        # Create sensor suite
        sensor_suite = create_default_sensor_suite()
        
        # Run environment with sensors
        state, _ = env.reset()
        
        robot_pos = env.robot_position
        robot_orientation = env.robot_orientation
        
        readings = sensor_suite.get_all_readings(robot_pos, robot_orientation)
        
        assert 'lidar' in readings
        assert 'camera' in readings
        assert 'imu' in readings
    
    def test_controller_integration(self):
        """Test controller integration."""
        # Create controller
        controller = PIDController()
        
        # Create environment
        env = make_navigation_env(env_type="continuous", grid_size=(5, 5))
        
        # Run controller with environment
        state, _ = env.reset()
        current_state = np.array([env.robot_position[0], env.robot_position[1], env.robot_orientation])
        target_state = np.array([env.target_position[0], env.target_position[1], 0.0])
        
        command = controller.compute_command(current_state, target_state)
        
        assert command is not None
        assert len(command) == 2


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
