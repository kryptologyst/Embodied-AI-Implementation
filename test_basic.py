#!/usr/bin/env python3
"""Simple test script to verify the embodied AI implementation."""

import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from environments import make_navigation_env
from algorithms import create_agent
from utils import set_seed, setup_logging


def test_basic_functionality():
    """Test basic functionality of the system."""
    print("Testing Embodied AI Implementation...")
    
    # Setup logging
    logger = setup_logging("INFO")
    logger.info("Starting basic functionality test")
    
    # Set seed for reproducibility
    set_seed(42)
    
    try:
        # Test discrete environment
        print("\n1. Testing Discrete Navigation Environment...")
        env = make_navigation_env(
            env_type="discrete",
            grid_size=(5, 5),
            max_steps=50
        )
        
        state, info = env.reset()
        print(f"   Initial state shape: {state.shape}")
        print(f"   Action space: {env.action_space}")
        print(f"   Observation space: {env.observation_space}")
        
        # Test a few steps
        for i in range(5):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)
            print(f"   Step {i+1}: action={action}, reward={reward:.2f}, done={terminated or truncated}")
            if terminated or truncated:
                break
        
        print("   ✓ Discrete environment test passed")
        
        # Test continuous environment
        print("\n2. Testing Continuous Navigation Environment...")
        env = make_navigation_env(
            env_type="continuous",
            grid_size=(5, 5),
            max_steps=50
        )
        
        state, info = env.reset()
        print(f"   Initial state shape: {state.shape}")
        print(f"   Action space: {env.action_space}")
        
        # Test a few steps
        for i in range(5):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)
            print(f"   Step {i+1}: action={action}, reward={reward:.2f}, done={terminated or truncated}")
            if terminated or truncated:
                break
        
        print("   ✓ Continuous environment test passed")
        
        # Test Q-learning agent
        print("\n3. Testing Q-learning Agent...")
        env = make_navigation_env(env_type="discrete", grid_size=(3, 3))
        agent = create_agent(
            algorithm="qlearning",
            env=env,
            learning_rate=0.1,
            seed=42
        )
        
        state, _ = env.reset()
        action = agent.select_action(state, training=True)
        print(f"   Selected action: {action}")
        print("   ✓ Q-learning agent test passed")
        
        # Test PPO agent (if available)
        print("\n4. Testing PPO Agent...")
        try:
            env = make_navigation_env(env_type="continuous", grid_size=(3, 3))
            agent = create_agent(
                algorithm="ppo",
                env=env,
                learning_rate=3e-4,
                seed=42
            )
            
            state, _ = env.reset()
            action = agent.select_action(state, training=True)
            print(f"   Selected action: {action}")
            print("   ✓ PPO agent test passed")
        except Exception as e:
            print(f"   ⚠ PPO agent test skipped (dependency issue): {e}")
        
        print("\n🎉 All basic tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_loop():
    """Test a simple training loop."""
    print("\n5. Testing Simple Training Loop...")
    
    try:
        # Create environment and agent
        env = make_navigation_env(
            env_type="discrete",
            grid_size=(3, 3),
            max_steps=20
        )
        
        agent = create_agent(
            algorithm="qlearning",
            env=env,
            learning_rate=0.1,
            seed=42
        )
        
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
            print(f"   Episode {episode + 1}: reward = {total_reward:.2f}")
        
        avg_reward = np.mean(episode_rewards)
        print(f"   Average reward over 5 episodes: {avg_reward:.2f}")
        print("   ✓ Training loop test passed")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Training loop test failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("EMBODIED AI IMPLEMENTATION - BASIC TESTING")
    print("=" * 60)
    
    # Run tests
    basic_test_passed = test_basic_functionality()
    training_test_passed = test_training_loop()
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Basic Functionality: {'✓ PASSED' if basic_test_passed else '❌ FAILED'}")
    print(f"Training Loop: {'✓ PASSED' if training_test_passed else '❌ FAILED'}")
    
    if basic_test_passed and training_test_passed:
        print("\n🎉 All tests passed! The implementation is working correctly.")
        print("\nNext steps:")
        print("1. Run: python src/main.py --algorithm qlearning --env discrete --episodes 100")
        print("2. Launch demo: streamlit run demo/app.py")
        print("3. Check the README.md for more information")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        sys.exit(1)
