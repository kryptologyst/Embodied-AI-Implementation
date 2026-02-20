#!/usr/bin/env python3
"""Evaluation script for embodied AI algorithms."""

import sys
import os
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from environments import make_navigation_env
from algorithms import create_agent
from utils import set_seed, setup_logging


def evaluate_algorithm(
    algorithm: str,
    env_type: str,
    episodes: int = 100,
    seed: int = 42,
    grid_size: int = 10
) -> dict:
    """Evaluate an algorithm on the navigation task.
    
    Args:
        algorithm: RL algorithm name
        env_type: Environment type ('discrete' or 'continuous')
        episodes: Number of evaluation episodes
        seed: Random seed
        grid_size: Grid size for environment
        
    Returns:
        Evaluation results dictionary
    """
    print(f"Evaluating {algorithm} on {env_type} environment...")
    
    # Set seed
    set_seed(seed)
    
    # Create environment
    env = make_navigation_env(
        env_type=env_type,
        grid_size=(grid_size, grid_size),
        max_steps=200
    )
    
    # Create agent
    agent = create_agent(
        algorithm=algorithm,
        env=env,
        learning_rate=0.1,
        seed=seed
    )
    
    # Run evaluation episodes
    episode_rewards = []
    episode_lengths = []
    success_rates = []
    collision_rates = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        episode_length = 0
        success = False
        collision = False
        
        done = False
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            episode_length += 1
            
            if info.get('collision', False):
                collision = True
            if terminated and not collision:
                success = True
            
            state = next_state
            done = terminated or truncated
        
        episode_rewards.append(total_reward)
        episode_lengths.append(episode_length)
        success_rates.append(success)
        collision_rates.append(collision)
        
        if (episode + 1) % 20 == 0:
            print(f"  Episode {episode + 1}/{episodes}")
    
    # Compute statistics
    results = {
        'algorithm': algorithm,
        'env_type': env_type,
        'episodes': episodes,
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'avg_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'success_rate': np.mean(success_rates) * 100,
        'collision_rate': np.mean(collision_rates) * 100,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'success_rates': success_rates,
        'collision_rates': collision_rates
    }
    
    print(f"  Results: Avg Reward = {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"           Success Rate = {results['success_rate']:.1f}%")
    print(f"           Collision Rate = {results['collision_rate']:.1f}%")
    
    return results


def create_leaderboard(results_list: list) -> None:
    """Create a leaderboard from evaluation results.
    
    Args:
        results_list: List of evaluation results
    """
    print("\n" + "="*80)
    print("LEADERBOARD - Navigation Performance")
    print("="*80)
    print(f"{'Algorithm':<12} {'Environment':<12} {'Avg Reward':<12} {'Success Rate':<12} {'Collision Rate':<12}")
    print("-"*80)
    
    # Sort by average reward
    sorted_results = sorted(results_list, key=lambda x: x['avg_reward'], reverse=True)
    
    for result in sorted_results:
        print(f"{result['algorithm']:<12} {result['env_type']:<12} "
              f"{result['avg_reward']:<12.2f} {result['success_rate']:<12.1f}% "
              f"{result['collision_rate']:<12.1f}%")
    
    print("="*80)


def plot_results(results_list: list, save_path: str = "assets/evaluation_results.png") -> None:
    """Plot evaluation results.
    
    Args:
        results_list: List of evaluation results
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Extract data
    algorithms = [r['algorithm'] for r in results_list]
    env_types = [r['env_type'] for r in results_list]
    avg_rewards = [r['avg_reward'] for r in results_list]
    success_rates = [r['success_rate'] for r in results_list]
    collision_rates = [r['collision_rate'] for r in results_list]
    avg_lengths = [r['avg_length'] for r in results_list]
    
    # Plot 1: Average Rewards
    axes[0, 0].bar(range(len(algorithms)), avg_rewards)
    axes[0, 0].set_title('Average Rewards')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_xticks(range(len(algorithms)))
    axes[0, 0].set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, env_types)], rotation=45)
    
    # Plot 2: Success Rates
    axes[0, 1].bar(range(len(algorithms)), success_rates)
    axes[0, 1].set_title('Success Rates')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_xticks(range(len(algorithms)))
    axes[0, 1].set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, env_types)], rotation=45)
    
    # Plot 3: Collision Rates
    axes[1, 0].bar(range(len(algorithms)), collision_rates)
    axes[1, 0].set_title('Collision Rates')
    axes[1, 0].set_ylabel('Collision Rate (%)')
    axes[1, 0].set_xticks(range(len(algorithms)))
    axes[1, 0].set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, env_types)], rotation=45)
    
    # Plot 4: Episode Lengths
    axes[1, 1].bar(range(len(algorithms)), avg_lengths)
    axes[1, 1].set_title('Average Episode Lengths')
    axes[1, 1].set_ylabel('Steps')
    axes[1, 1].set_xticks(range(len(algorithms)))
    axes[1, 1].set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, env_types)], rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate embodied AI algorithms")
    parser.add_argument("--algorithms", nargs="+", default=["qlearning", "ppo", "sac"],
                       help="Algorithms to evaluate")
    parser.add_argument("--env_types", nargs="+", default=["discrete", "continuous"],
                       help="Environment types to evaluate")
    parser.add_argument("--episodes", type=int, default=100,
                       help="Number of evaluation episodes")
    parser.add_argument("--grid_size", type=int, default=10,
                       help="Grid size for environment")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--output", type=str, default="assets/evaluation_results.json",
                       help="Output file for results")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging("INFO")
    logger.info("Starting algorithm evaluation")
    
    # Create output directory
    Path("assets").mkdir(exist_ok=True)
    
    # Run evaluations
    all_results = []
    
    for algorithm in args.algorithms:
        for env_type in args.env_types:
            try:
                result = evaluate_algorithm(
                    algorithm=algorithm,
                    env_type=env_type,
                    episodes=args.episodes,
                    seed=args.seed,
                    grid_size=args.grid_size
                )
                all_results.append(result)
            except Exception as e:
                print(f"Failed to evaluate {algorithm} on {env_type}: {e}")
                continue
    
    # Create leaderboard
    if all_results:
        create_leaderboard(all_results)
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {args.output}")
        
        # Create plots
        plot_results(all_results)
        
        print("\nEvaluation completed successfully!")
    else:
        print("No successful evaluations. Please check your configuration.")


if __name__ == "__main__":
    main()
