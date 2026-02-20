"""Main entry point for the embodied AI system."""

import argparse
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import hydra
from omegaconf import DictConfig, OmegaConf

from environments import make_navigation_env
from algorithms import create_agent
from utils import setup_logging, set_seed, create_directory_structure, Config


class EmbodiedAITrainer:
    """Main trainer class for embodied AI system."""
    
    def __init__(self, config: DictConfig):
        """Initialize trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = setup_logging(config.get('log_level', 'INFO'))
        
        # Set random seed
        if config.get('seed') is not None:
            set_seed(config.seed)
        
        # Create directories
        create_directory_structure('.')
        
        # Initialize environment
        self.env = self._create_environment()
        
        # Initialize agent
        self.agent = self._create_agent()
        
        # Training metrics
        self.training_metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'success_rate': [],
            'collision_rate': []
        }
    
    def _create_environment(self):
        """Create training environment."""
        env_config = self.config.environment
        
        env = make_navigation_env(
            env_type=env_config.type,
            grid_size=tuple(env_config.grid_size),
            max_steps=env_config.max_steps,
            render_mode=env_config.get('render_mode')
        )
        
        self.logger.info(f"Created {env_config.type} navigation environment")
        return env
    
    def _create_agent(self):
        """Create RL agent."""
        agent_config = self.config.algorithm
        
        agent = create_agent(
            algorithm=agent_config.name,
            env=self.env,
            learning_rate=agent_config.learning_rate,
            seed=self.config.get('seed')
        )
        
        self.logger.info(f"Created {agent_config.name} agent")
        return agent
    
    def train(self) -> Dict[str, Any]:
        """Train the agent.
        
        Returns:
            Training results
        """
        training_config = self.config.training
        
        self.logger.info(f"Starting training for {training_config.episodes} episodes")
        
        for episode in range(training_config.episodes):
            episode_reward, episode_length, success, collision = self._run_episode()
            
            # Track metrics
            self.training_metrics['episode_rewards'].append(episode_reward)
            self.training_metrics['episode_lengths'].append(episode_length)
            self.training_metrics['success_rate'].append(success)
            self.training_metrics['collision_rate'].append(collision)
            
            # Log progress
            if episode % training_config.log_interval == 0:
                self._log_progress(episode)
            
            # Save checkpoint
            if episode % training_config.save_interval == 0 and episode > 0:
                self._save_checkpoint(episode)
        
        # Final evaluation
        final_results = self._evaluate()
        
        self.logger.info("Training completed")
        return final_results
    
    def _run_episode(self) -> tuple:
        """Run a single episode.
        
        Returns:
            Tuple of (reward, length, success, collision)
        """
        state, _ = self.env.reset()
        total_reward = 0
        episode_length = 0
        success = False
        collision = False
        
        done = False
        while not done:
            action = self.agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            
            total_reward += reward
            episode_length += 1
            
            # Check for success or collision
            if info.get('collision', False):
                collision = True
            if terminated and not collision:
                success = True
            
            # Update agent (for algorithms that need it)
            if hasattr(self.agent, 'update'):
                batch = {
                    'states': np.array([state]),
                    'actions': np.array([action]),
                    'rewards': np.array([reward]),
                    'next_states': np.array([next_state])
                }
                self.agent.update(batch)
            
            state = next_state
            done = terminated or truncated
        
        return total_reward, episode_length, success, collision
    
    def _log_progress(self, episode: int) -> None:
        """Log training progress.
        
        Args:
            episode: Current episode number
        """
        recent_rewards = self.training_metrics['episode_rewards'][-100:]
        recent_success = self.training_metrics['success_rate'][-100:]
        
        avg_reward = np.mean(recent_rewards)
        success_rate = np.mean(recent_success) * 100
        
        self.logger.info(
            f"Episode {episode}: Avg Reward = {avg_reward:.2f}, "
            f"Success Rate = {success_rate:.1f}%"
        )
    
    def _save_checkpoint(self, episode: int) -> None:
        """Save training checkpoint.
        
        Args:
            episode: Current episode number
        """
        checkpoint_path = f"checkpoints/checkpoint_episode_{episode}"
        self.agent.save(checkpoint_path)
        self.logger.info(f"Saved checkpoint at episode {episode}")
    
    def _evaluate(self, num_episodes: int = 100) -> Dict[str, Any]:
        """Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation results
        """
        self.logger.info(f"Evaluating agent over {num_episodes} episodes")
        
        eval_rewards = []
        eval_lengths = []
        eval_success = []
        eval_collisions = []
        
        for _ in range(num_episodes):
            state, _ = self.env.reset()
            total_reward = 0
            episode_length = 0
            success = False
            collision = False
            
            done = False
            while not done:
                action = self.agent.select_action(state, training=False)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                
                total_reward += reward
                episode_length += 1
                
                if info.get('collision', False):
                    collision = True
                if terminated and not collision:
                    success = True
                
                state = next_state
                done = terminated or truncated
            
            eval_rewards.append(total_reward)
            eval_lengths.append(episode_length)
            eval_success.append(success)
            eval_collisions.append(collision)
        
        results = {
            'avg_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'avg_length': np.mean(eval_lengths),
            'success_rate': np.mean(eval_success) * 100,
            'collision_rate': np.mean(eval_collisions) * 100,
            'episode_rewards': eval_rewards,
            'episode_lengths': eval_lengths
        }
        
        self.logger.info(
            f"Evaluation Results: Avg Reward = {results['avg_reward']:.2f} ± {results['std_reward']:.2f}, "
            f"Success Rate = {results['success_rate']:.1f}%, "
            f"Collision Rate = {results['collision_rate']:.1f}%"
        )
        
        return results


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig) -> None:
    """Main function."""
    # Override config with command line arguments if provided
    parser = argparse.ArgumentParser(description="Embodied AI Training")
    parser.add_argument("--algorithm", type=str, help="RL algorithm to use")
    parser.add_argument("--env", type=str, help="Environment type")
    parser.add_argument("--episodes", type=int, help="Number of training episodes")
    parser.add_argument("--seed", type=int, help="Random seed")
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    if args.algorithm:
        cfg.algorithm.name = args.algorithm
    if args.env:
        cfg.environment.type = args.env
    if args.episodes:
        cfg.training.episodes = args.episodes
    if args.seed:
        cfg.seed = args.seed
    
    # Create and run trainer
    trainer = EmbodiedAITrainer(cfg)
    results = trainer.train()
    
    # Save final results
    import json
    with open("assets/training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
