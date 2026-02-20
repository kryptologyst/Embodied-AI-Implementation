"""Comprehensive evaluation metrics and leaderboard for embodied AI."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from dataclasses import dataclass
from pathlib import Path
import json
import time
from collections import defaultdict


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    # Navigation metrics
    success_rate: float
    collision_rate: float
    avg_path_length: float
    avg_time_to_goal: float
    path_efficiency: float  # ratio of optimal to actual path length
    
    # Control metrics
    avg_control_effort: float
    avg_jerk: float
    smoothness_score: float
    
    # Learning metrics
    sample_efficiency: int  # episodes to reach threshold
    convergence_rate: float
    stability_score: float  # variance in performance
    
    # Safety metrics
    safety_violations: int
    emergency_stops: int
    
    # General metrics
    avg_reward: float
    std_reward: float
    min_reward: float
    max_reward: float


class MetricsCalculator:
    """Calculate comprehensive evaluation metrics."""
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_navigation_metrics(
        self, 
        trajectories: List[List[np.ndarray]], 
        targets: List[np.ndarray],
        optimal_paths: Optional[List[float]] = None
    ) -> Dict[str, float]:
        """Calculate navigation-specific metrics.
        
        Args:
            trajectories: List of robot trajectories
            targets: List of target positions
            optimal_paths: List of optimal path lengths
            
        Returns:
            Dictionary of navigation metrics
        """
        success_count = 0
        collision_count = 0
        path_lengths = []
        times_to_goal = []
        path_efficiencies = []
        
        for i, (trajectory, target) in enumerate(zip(trajectories, targets)):
            if len(trajectory) == 0:
                continue
            
            # Check success (reached target within threshold)
            final_pos = trajectory[-1]
            distance_to_target = np.linalg.norm(final_pos - target)
            success_threshold = 0.5
            
            if distance_to_target <= success_threshold:
                success_count += 1
                times_to_goal.append(len(trajectory))
            else:
                times_to_goal.append(len(trajectory))  # Failed episodes still have time
            
            # Calculate path length
            path_length = 0.0
            for j in range(1, len(trajectory)):
                path_length += np.linalg.norm(trajectory[j] - trajectory[j-1])
            path_lengths.append(path_length)
            
            # Calculate path efficiency
            if optimal_paths and i < len(optimal_paths):
                optimal_length = optimal_paths[i]
                if optimal_length > 0:
                    efficiency = optimal_length / path_length
                    path_efficiencies.append(efficiency)
            
            # Simple collision detection (would be more sophisticated in real implementation)
            if len(trajectory) > 1:
                # Check for sudden stops or erratic movement (proxy for collision)
                velocities = []
                for j in range(1, len(trajectory)):
                    vel = np.linalg.norm(trajectory[j] - trajectory[j-1])
                    velocities.append(vel)
                
                if len(velocities) > 0:
                    avg_velocity = np.mean(velocities)
                    if avg_velocity < 0.1:  # Very slow movement might indicate collision
                        collision_count += 1
        
        total_episodes = len(trajectories)
        
        return {
            'success_rate': success_count / total_episodes if total_episodes > 0 else 0.0,
            'collision_rate': collision_count / total_episodes if total_episodes > 0 else 0.0,
            'avg_path_length': np.mean(path_lengths) if path_lengths else 0.0,
            'avg_time_to_goal': np.mean(times_to_goal) if times_to_goal else 0.0,
            'path_efficiency': np.mean(path_efficiencies) if path_efficiencies else 0.0
        }
    
    def calculate_control_metrics(
        self, 
        control_commands: List[List[np.ndarray]]
    ) -> Dict[str, float]:
        """Calculate control-specific metrics.
        
        Args:
            control_commands: List of control command sequences
            
        Returns:
            Dictionary of control metrics
        """
        all_efforts = []
        all_jerks = []
        smoothness_scores = []
        
        for commands in control_commands:
            if len(commands) < 2:
                continue
            
            commands = np.array(commands)
            
            # Control effort (sum of squared commands)
            effort = np.sum(np.linalg.norm(commands, axis=1))
            all_efforts.append(effort)
            
            # Jerk (rate of change of acceleration)
            if len(commands) > 2:
                accelerations = np.diff(commands, axis=0)
                jerks = np.diff(accelerations, axis=0)
                avg_jerk = np.mean(np.linalg.norm(jerks, axis=1))
                all_jerks.append(avg_jerk)
            
            # Smoothness (inverse of command variance)
            if len(commands) > 1:
                command_variance = np.var(commands, axis=0)
                smoothness = 1.0 / (1.0 + np.sum(command_variance))
                smoothness_scores.append(smoothness)
        
        return {
            'avg_control_effort': np.mean(all_efforts) if all_efforts else 0.0,
            'avg_jerk': np.mean(all_jerks) if all_jerks else 0.0,
            'smoothness_score': np.mean(smoothness_scores) if smoothness_scores else 0.0
        }
    
    def calculate_learning_metrics(
        self, 
        episode_rewards: List[float],
        threshold: float = 50.0
    ) -> Dict[str, float]:
        """Calculate learning-specific metrics.
        
        Args:
            episode_rewards: List of episode rewards
            threshold: Performance threshold for sample efficiency
            
        Returns:
            Dictionary of learning metrics
        """
        if not episode_rewards:
            return {
                'sample_efficiency': 0,
                'convergence_rate': 0.0,
                'stability_score': 0.0
            }
        
        # Sample efficiency (episodes to reach threshold)
        sample_efficiency = 0
        for i, reward in enumerate(episode_rewards):
            if reward >= threshold:
                sample_efficiency = i + 1
                break
        
        # Convergence rate (slope of learning curve)
        if len(episode_rewards) > 10:
            # Use moving average for convergence calculation
            window_size = min(50, len(episode_rewards) // 4)
            moving_avg = pd.Series(episode_rewards).rolling(window_size).mean()
            valid_indices = ~moving_avg.isna()
            
            if np.sum(valid_indices) > 1:
                x = np.arange(len(episode_rewards))[valid_indices]
                y = moving_avg[valid_indices]
                convergence_rate = np.polyfit(x, y, 1)[0]
            else:
                convergence_rate = 0.0
        else:
            convergence_rate = 0.0
        
        # Stability score (inverse of reward variance)
        reward_variance = np.var(episode_rewards)
        stability_score = 1.0 / (1.0 + reward_variance)
        
        return {
            'sample_efficiency': sample_efficiency,
            'convergence_rate': convergence_rate,
            'stability_score': stability_score
        }
    
    def calculate_safety_metrics(
        self, 
        safety_events: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """Calculate safety-specific metrics.
        
        Args:
            safety_events: List of safety event dictionaries
            
        Returns:
            Dictionary of safety metrics
        """
        safety_violations = 0
        emergency_stops = 0
        
        for event in safety_events:
            if event.get('type') == 'safety_violation':
                safety_violations += 1
            elif event.get('type') == 'emergency_stop':
                emergency_stops += 1
        
        return {
            'safety_violations': safety_violations,
            'emergency_stops': emergency_stops
        }
    
    def calculate_comprehensive_metrics(
        self,
        trajectories: List[List[np.ndarray]],
        targets: List[np.ndarray],
        control_commands: List[List[np.ndarray]],
        episode_rewards: List[float],
        safety_events: Optional[List[Dict[str, Any]]] = None,
        optimal_paths: Optional[List[float]] = None
    ) -> EvaluationMetrics:
        """Calculate comprehensive evaluation metrics.
        
        Args:
            trajectories: List of robot trajectories
            targets: List of target positions
            control_commands: List of control command sequences
            episode_rewards: List of episode rewards
            safety_events: List of safety events
            optimal_paths: List of optimal path lengths
            
        Returns:
            Comprehensive evaluation metrics
        """
        # Calculate individual metric categories
        nav_metrics = self.calculate_navigation_metrics(trajectories, targets, optimal_paths)
        control_metrics = self.calculate_control_metrics(control_commands)
        learning_metrics = self.calculate_learning_metrics(episode_rewards)
        
        safety_events = safety_events or []
        safety_metrics = self.calculate_safety_metrics(safety_events)
        
        # Calculate general metrics
        if episode_rewards:
            avg_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            min_reward = np.min(episode_rewards)
            max_reward = np.max(episode_rewards)
        else:
            avg_reward = std_reward = min_reward = max_reward = 0.0
        
        return EvaluationMetrics(
            # Navigation metrics
            success_rate=nav_metrics['success_rate'],
            collision_rate=nav_metrics['collision_rate'],
            avg_path_length=nav_metrics['avg_path_length'],
            avg_time_to_goal=nav_metrics['avg_time_to_goal'],
            path_efficiency=nav_metrics['path_efficiency'],
            
            # Control metrics
            avg_control_effort=control_metrics['avg_control_effort'],
            avg_jerk=control_metrics['avg_jerk'],
            smoothness_score=control_metrics['smoothness_score'],
            
            # Learning metrics
            sample_efficiency=learning_metrics['sample_efficiency'],
            convergence_rate=learning_metrics['convergence_rate'],
            stability_score=learning_metrics['stability_score'],
            
            # Safety metrics
            safety_violations=safety_metrics['safety_violations'],
            emergency_stops=safety_metrics['emergency_stops'],
            
            # General metrics
            avg_reward=avg_reward,
            std_reward=std_reward,
            min_reward=min_reward,
            max_reward=max_reward
        )


class Leaderboard:
    """Leaderboard for comparing algorithm performance."""
    
    def __init__(self):
        """Initialize leaderboard."""
        self.results: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)
    
    def add_result(
        self,
        algorithm: str,
        environment: str,
        metrics: EvaluationMetrics,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add result to leaderboard.
        
        Args:
            algorithm: Algorithm name
            environment: Environment name
            metrics: Evaluation metrics
            config: Algorithm configuration
        """
        result = {
            'algorithm': algorithm,
            'environment': environment,
            'timestamp': time.time(),
            'config': config or {},
            'metrics': metrics
        }
        
        self.results.append(result)
        self.logger.info(f"Added result for {algorithm} on {environment}")
    
    def get_leaderboard(
        self, 
        environment: Optional[str] = None,
        sort_by: str = 'success_rate'
    ) -> pd.DataFrame:
        """Get leaderboard as DataFrame.
        
        Args:
            environment: Filter by environment (None for all)
            sort_by: Metric to sort by
            
        Returns:
            Leaderboard DataFrame
        """
        if not self.results:
            return pd.DataFrame()
        
        # Filter results
        filtered_results = self.results
        if environment:
            filtered_results = [r for r in self.results if r['environment'] == environment]
        
        # Convert to DataFrame
        data = []
        for result in filtered_results:
            row = {
                'algorithm': result['algorithm'],
                'environment': result['environment'],
                'timestamp': result['timestamp'],
                'success_rate': result['metrics'].success_rate,
                'collision_rate': result['metrics'].collision_rate,
                'avg_path_length': result['metrics'].avg_path_length,
                'avg_time_to_goal': result['metrics'].avg_time_to_goal,
                'path_efficiency': result['metrics'].path_efficiency,
                'avg_control_effort': result['metrics'].avg_control_effort,
                'avg_jerk': result['metrics'].avg_jerk,
                'smoothness_score': result['metrics'].smoothness_score,
                'sample_efficiency': result['metrics'].sample_efficiency,
                'convergence_rate': result['metrics'].convergence_rate,
                'stability_score': result['metrics'].stability_score,
                'safety_violations': result['metrics'].safety_violations,
                'emergency_stops': result['metrics'].emergency_stops,
                'avg_reward': result['metrics'].avg_reward,
                'std_reward': result['metrics'].std_reward
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Sort by specified metric
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=False)
        
        return df
    
    def print_leaderboard(
        self, 
        environment: Optional[str] = None,
        top_k: int = 10
    ) -> None:
        """Print formatted leaderboard.
        
        Args:
            environment: Filter by environment
            top_k: Number of top results to show
        """
        df = self.get_leaderboard(environment)
        
        if df.empty:
            print("No results available.")
            return
        
        print("\n" + "="*100)
        print("EMBODIED AI LEADERBOARD")
        print("="*100)
        
        # Select columns to display
        display_columns = [
            'algorithm', 'environment', 'success_rate', 'collision_rate',
            'path_efficiency', 'avg_reward', 'sample_efficiency'
        ]
        
        available_columns = [col for col in display_columns if col in df.columns]
        display_df = df[available_columns].head(top_k)
        
        # Format the display
        if 'success_rate' in display_df.columns:
            display_df['success_rate'] = display_df['success_rate'].apply(lambda x: f"{x:.1%}")
        if 'collision_rate' in display_df.columns:
            display_df['collision_rate'] = display_df['collision_rate'].apply(lambda x: f"{x:.1%}")
        if 'path_efficiency' in display_df.columns:
            display_df['path_efficiency'] = display_df['path_efficiency'].apply(lambda x: f"{x:.2f}")
        if 'avg_reward' in display_df.columns:
            display_df['avg_reward'] = display_df['avg_reward'].apply(lambda x: f"{x:.2f}")
        
        print(display_df.to_string(index=False))
        print("="*100)
    
    def save_leaderboard(self, filepath: str) -> None:
        """Save leaderboard to file.
        
        Args:
            filepath: Path to save file
        """
        df = self.get_leaderboard()
        df.to_csv(filepath, index=False)
        self.logger.info(f"Saved leaderboard to {filepath}")
    
    def load_leaderboard(self, filepath: str) -> None:
        """Load leaderboard from file.
        
        Args:
            filepath: Path to load file from
        """
        if Path(filepath).exists():
            df = pd.read_csv(filepath)
            # Convert back to results format
            self.results = []
            for _, row in df.iterrows():
                metrics = EvaluationMetrics(
                    success_rate=row['success_rate'],
                    collision_rate=row['collision_rate'],
                    avg_path_length=row['avg_path_length'],
                    avg_time_to_goal=row['avg_time_to_goal'],
                    path_efficiency=row['path_efficiency'],
                    avg_control_effort=row['avg_control_effort'],
                    avg_jerk=row['avg_jerk'],
                    smoothness_score=row['smoothness_score'],
                    sample_efficiency=row['sample_efficiency'],
                    convergence_rate=row['convergence_rate'],
                    stability_score=row['stability_score'],
                    safety_violations=row['safety_violations'],
                    emergency_stops=row['emergency_stops'],
                    avg_reward=row['avg_reward'],
                    std_reward=row['std_reward']
                )
                
                result = {
                    'algorithm': row['algorithm'],
                    'environment': row['environment'],
                    'timestamp': row['timestamp'],
                    'config': {},
                    'metrics': metrics
                }
                self.results.append(result)
            
            self.logger.info(f"Loaded leaderboard from {filepath}")


def create_evaluation_report(
    results: List[Dict[str, Any]], 
    output_dir: str = "assets"
) -> None:
    """Create comprehensive evaluation report.
    
    Args:
        results: List of evaluation results
        output_dir: Output directory for reports
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Create leaderboard
    leaderboard = Leaderboard()
    for result in results:
        leaderboard.add_result(
            algorithm=result['algorithm'],
            environment=result['environment'],
            metrics=result['metrics'],
            config=result.get('config', {})
        )
    
    # Print leaderboard
    leaderboard.print_leaderboard()
    
    # Save leaderboard
    leaderboard.save_leaderboard(str(output_path / "leaderboard.csv"))
    
    # Create visualizations
    create_evaluation_plots(results, str(output_path))
    
    print(f"\nEvaluation report saved to {output_dir}/")


def create_evaluation_plots(
    results: List[Dict[str, Any]], 
    output_dir: str
) -> None:
    """Create evaluation plots.
    
    Args:
        results: List of evaluation results
        output_dir: Output directory for plots
    """
    if not results:
        return
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # Extract data
    algorithms = [r['algorithm'] for r in results]
    environments = [r['environment'] for r in results]
    success_rates = [r['metrics'].success_rate for r in results]
    collision_rates = [r['metrics'].collision_rate for r in results]
    avg_rewards = [r['metrics'].avg_reward for r in results]
    path_efficiencies = [r['metrics'].path_efficiency for r in results]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Success Rates
    ax1 = axes[0, 0]
    bars1 = ax1.bar(range(len(algorithms)), success_rates)
    ax1.set_title('Success Rates by Algorithm')
    ax1.set_ylabel('Success Rate')
    ax1.set_xticks(range(len(algorithms)))
    ax1.set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, environments)], rotation=45)
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, rate in zip(bars1, success_rates):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{rate:.1%}', ha='center', va='bottom')
    
    # Plot 2: Collision Rates
    ax2 = axes[0, 1]
    bars2 = ax2.bar(range(len(algorithms)), collision_rates, color='red', alpha=0.7)
    ax2.set_title('Collision Rates by Algorithm')
    ax2.set_ylabel('Collision Rate')
    ax2.set_xticks(range(len(algorithms)))
    ax2.set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, environments)], rotation=45)
    ax2.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, rate in zip(bars2, collision_rates):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{rate:.1%}', ha='center', va='bottom')
    
    # Plot 3: Average Rewards
    ax3 = axes[1, 0]
    bars3 = ax3.bar(range(len(algorithms)), avg_rewards, color='green', alpha=0.7)
    ax3.set_title('Average Rewards by Algorithm')
    ax3.set_ylabel('Average Reward')
    ax3.set_xticks(range(len(algorithms)))
    ax3.set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, environments)], rotation=45)
    
    # Add value labels on bars
    for bar, reward in zip(bars3, avg_rewards):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{reward:.1f}', ha='center', va='bottom')
    
    # Plot 4: Path Efficiency
    ax4 = axes[1, 1]
    bars4 = ax4.bar(range(len(algorithms)), path_efficiencies, color='blue', alpha=0.7)
    ax4.set_title('Path Efficiency by Algorithm')
    ax4.set_ylabel('Path Efficiency')
    ax4.set_xticks(range(len(algorithms)))
    ax4.set_xticklabels([f"{alg}\n({env})" for alg, env in zip(algorithms, environments)], rotation=45)
    ax4.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, efficiency in zip(bars4, path_efficiencies):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{efficiency:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/evaluation_plots.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation plots saved to {output_dir}/evaluation_plots.png")
