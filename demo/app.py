"""Interactive demo for embodied AI system."""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import json
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from environments import make_navigation_env
from algorithms import create_agent
from utils import set_seed


def main():
    """Main demo function."""
    st.set_page_config(
        page_title="Embodied AI Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Embodied AI Implementation Demo")
    st.markdown("Interactive demonstration of reinforcement learning for robot navigation")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Algorithm selection
    algorithm = st.sidebar.selectbox(
        "RL Algorithm",
        ["qlearning", "ppo", "sac"],
        index=0
    )
    
    # Environment selection
    env_type = st.sidebar.selectbox(
        "Environment Type",
        ["discrete", "continuous"],
        index=0
    )
    
    # Training parameters
    st.sidebar.subheader("Training Parameters")
    episodes = st.sidebar.slider("Episodes", 100, 2000, 1000)
    learning_rate = st.sidebar.slider("Learning Rate", 0.001, 0.5, 0.1, 0.001)
    seed = st.sidebar.number_input("Random Seed", 0, 1000, 42)
    
    # Environment parameters
    st.sidebar.subheader("Environment Parameters")
    grid_size = st.sidebar.slider("Grid Size", 5, 20, 10)
    max_steps = st.sidebar.slider("Max Steps per Episode", 50, 500, 200)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Training", "Evaluation", "Visualization", "About"])
    
    with tab1:
        training_tab(algorithm, env_type, episodes, learning_rate, seed, grid_size, max_steps)
    
    with tab2:
        evaluation_tab(algorithm, env_type, seed, grid_size, max_steps)
    
    with tab3:
        visualization_tab()
    
    with tab4:
        about_tab()


def training_tab(algorithm, env_type, episodes, learning_rate, seed, grid_size, max_steps):
    """Training tab."""
    st.header("🚀 Training")
    
    if st.button("Start Training", type="primary"):
        with st.spinner("Training in progress..."):
            # Set seed
            set_seed(seed)
            
            # Create environment
            env = make_navigation_env(
                env_type=env_type,
                grid_size=(grid_size, grid_size),
                max_steps=max_steps
            )
            
            # Create agent
            agent = create_agent(
                algorithm=algorithm,
                env=env,
                learning_rate=learning_rate,
                seed=seed
            )
            
            # Training loop
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            episode_rewards = []
            episode_lengths = []
            success_rates = []
            
            for episode in range(episodes):
                state, _ = env.reset()
                total_reward = 0
                episode_length = 0
                success = False
                
                done = False
                while not done:
                    action = agent.select_action(state, training=True)
                    next_state, reward, terminated, truncated, info = env.step(action)
                    
                    total_reward += reward
                    episode_length += 1
                    
                    if terminated and not info.get('collision', False):
                        success = True
                    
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
                episode_lengths.append(episode_length)
                success_rates.append(success)
                
                # Update progress
                progress = (episode + 1) / episodes
                progress_bar.progress(progress)
                status_text.text(f"Episode {episode + 1}/{episodes}")
            
            # Save results
            results = {
                'episode_rewards': episode_rewards,
                'episode_lengths': episode_lengths,
                'success_rates': success_rates,
                'algorithm': algorithm,
                'env_type': env_type,
                'episodes': episodes
            }
            
            with open("assets/training_results.json", "w") as f:
                json.dump(results, f)
            
            st.success("Training completed!")
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Final Avg Reward", f"{np.mean(episode_rewards[-100:]):.2f}")
            
            with col2:
                st.metric("Final Success Rate", f"{np.mean(success_rates[-100:]) * 100:.1f}%")
            
            with col3:
                st.metric("Final Avg Length", f"{np.mean(episode_lengths[-100:]):.1f}")
            
            # Plot training curves
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=("Episode Rewards", "Success Rate", "Episode Length", "Moving Average Reward"),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # Episode rewards
            fig.add_trace(
                go.Scatter(y=episode_rewards, mode='lines', name='Reward'),
                row=1, col=1
            )
            
            # Success rate
            moving_success = pd.Series(success_rates).rolling(100).mean()
            fig.add_trace(
                go.Scatter(y=moving_success, mode='lines', name='Success Rate'),
                row=1, col=2
            )
            
            # Episode length
            fig.add_trace(
                go.Scatter(y=episode_lengths, mode='lines', name='Length'),
                row=2, col=1
            )
            
            # Moving average reward
            moving_reward = pd.Series(episode_rewards).rolling(100).mean()
            fig.add_trace(
                go.Scatter(y=moving_reward, mode='lines', name='Moving Avg'),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


def evaluation_tab(algorithm, env_type, seed, grid_size, max_steps):
    """Evaluation tab."""
    st.header("📊 Evaluation")
    
    if st.button("Run Evaluation", type="primary"):
        with st.spinner("Evaluating..."):
            # Set seed
            set_seed(seed)
            
            # Create environment
            env = make_navigation_env(
                env_type=env_type,
                grid_size=(grid_size, grid_size),
                max_steps=max_steps
            )
            
            # Create agent
            agent = create_agent(
                algorithm=algorithm,
                env=env,
                learning_rate=0.1,
                seed=seed
            )
            
            # Run evaluation episodes
            eval_episodes = 100
            eval_rewards = []
            eval_lengths = []
            eval_success = []
            eval_collisions = []
            
            for episode in range(eval_episodes):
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
                
                eval_rewards.append(total_reward)
                eval_lengths.append(episode_length)
                eval_success.append(success)
                eval_collisions.append(collision)
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Avg Reward", f"{np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
            
            with col2:
                st.metric("Success Rate", f"{np.mean(eval_success) * 100:.1f}%")
            
            with col3:
                st.metric("Collision Rate", f"{np.mean(eval_collisions) * 100:.1f}%")
            
            with col4:
                st.metric("Avg Episode Length", f"{np.mean(eval_lengths):.1f}")
            
            # Distribution plots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=("Reward Distribution", "Episode Length Distribution", 
                              "Success Rate", "Collision Rate"),
                specs=[[{"type": "histogram"}, {"type": "histogram"}],
                       [{"type": "indicator"}, {"type": "indicator"}]]
            )
            
            # Reward distribution
            fig.add_trace(
                go.Histogram(x=eval_rewards, name='Rewards'),
                row=1, col=1
            )
            
            # Episode length distribution
            fig.add_trace(
                go.Histogram(x=eval_lengths, name='Lengths'),
                row=1, col=2
            )
            
            # Success rate indicator
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=np.mean(eval_success) * 100,
                    title={'text': "Success Rate (%)"},
                    gauge={'axis': {'range': [None, 100]}}
                ),
                row=2, col=1
            )
            
            # Collision rate indicator
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=np.mean(eval_collisions) * 100,
                    title={'text': "Collision Rate (%)"},
                    gauge={'axis': {'range': [None, 100]}}
                ),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


def visualization_tab():
    """Visualization tab."""
    st.header("🎨 Visualization")
    
    # Check if training results exist
    results_path = Path("assets/training_results.json")
    if not results_path.exists():
        st.warning("No training results found. Please run training first.")
        return
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    st.subheader("Training Results Analysis")
    
    # Create environment for visualization
    env = make_navigation_env(
        env_type=results['env_type'],
        grid_size=(10, 10),
        max_steps=200,
        render_mode='rgb_array'
    )
    
    # Create agent
    agent = create_agent(
        algorithm=results['algorithm'],
        env=env,
        learning_rate=0.1,
        seed=42
    )
    
    if st.button("Generate Trajectory Visualization"):
        with st.spinner("Generating visualization..."):
            # Run a single episode and collect trajectory
            state, _ = env.reset()
            trajectory = [env.robot_position.copy()]
            
            done = False
            while not done:
                action = agent.select_action(state, training=False)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                trajectory.append(env.robot_position.copy())
                
                state = next_state
                done = terminated or truncated
            
            # Create trajectory plot
            trajectory = np.array(trajectory)
            
            fig = go.Figure()
            
            # Plot trajectory
            fig.add_trace(go.Scatter(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                mode='lines+markers',
                name='Robot Path',
                line=dict(color='blue', width=3),
                marker=dict(size=8)
            ))
            
            # Plot start and end points
            fig.add_trace(go.Scatter(
                x=[trajectory[0, 0]],
                y=[trajectory[0, 1]],
                mode='markers',
                name='Start',
                marker=dict(color='green', size=15, symbol='circle')
            ))
            
            fig.add_trace(go.Scatter(
                x=[trajectory[-1, 0]],
                y=[trajectory[-1, 1]],
                mode='markers',
                name='End',
                marker=dict(color='red', size=15, symbol='circle')
            ))
            
            fig.update_layout(
                title="Robot Navigation Trajectory",
                xaxis_title="X Position",
                yaxis_title="Y Position",
                showlegend=True,
                width=600,
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)


def about_tab():
    """About tab."""
    st.header("ℹ️ About")
    
    st.markdown("""
    ## Embodied AI Implementation
    
    This demo showcases a modern implementation of embodied AI systems for robot navigation using reinforcement learning.
    
    ### Features
    
    - **Multiple RL Algorithms**: Q-learning, PPO, and SAC
    - **Discrete and Continuous Environments**: Grid-based and continuous navigation
    - **Interactive Training**: Real-time training with progress visualization
    - **Comprehensive Evaluation**: Success rates, collision rates, and performance metrics
    - **Visualization**: Trajectory plotting and training curve analysis
    
    ### Algorithms
    
    1. **Q-Learning**: Tabular reinforcement learning for discrete action spaces
    2. **PPO (Proximal Policy Optimization)**: Policy gradient method for continuous control
    3. **SAC (Soft Actor-Critic)**: Off-policy algorithm with entropy regularization
    
    ### Safety Notice
    
    ⚠️ **This software is for research and educational purposes only.**
    
    - No real-time safety systems
    - No hardware emergency stops
    - Simulation-only implementation
    - See DISCLAIMER.md for important safety information
    
    ### Technical Details
    
    - **Framework**: PyTorch, Stable Baselines3, Gymnasium
    - **Visualization**: Streamlit, Plotly
    - **Configuration**: Hydra, OmegaConf
    - **Code Quality**: Type hints, Black formatting, Ruff linting
    
    ### Getting Started
    
    1. Select your preferred algorithm and environment
    2. Configure training parameters
    3. Start training and monitor progress
    4. Evaluate performance and visualize results
    
    For more information, see the README.md file.
    """)


if __name__ == "__main__":
    main()
