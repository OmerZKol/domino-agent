import torch
import numpy as np
import os
import time
from torch.utils.tensorboard import SummaryWriter
from DominoEnv import DominoEnv
from pytorch_agent.dqn_agent import DQNAgent

def train_dqn_agent():
    """Train DQN agent on domino environment"""
    
    # Hyperparameters
    TOTAL_EPISODES = 10000
    BATCH_SIZE = 32
    UPDATE_TARGET_FREQ = 100  # Update target network every 100 episodes
    SAVE_FREQ = 10000  # Save model every 10000 episodes

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create directories
    model_dir = f"pytorch_models/dqn_models/{int(time.time())}/"
    log_dir = f"pytorch_logs/dqn_logs/{int(time.time())}/"

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Initialize environment and agent
    env = DominoEnv()
    obs_size = env.get_observation_space_size()

    agent = DQNAgent(
        state_size=obs_size,
        action_size=56,  # 28 dominoes * 2 sides
        lr=0.001,
        policy="epsilon_greedy"
    )
    
    # Tensorboard logging
    writer = SummaryWriter(log_dir)
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    losses = []
    
    print("Starting DQN training...")
    print(f"Episodes: {TOTAL_EPISODES}")
    print(f"Observation size: {obs_size}")
    print(f"Action size: {agent.action_size}")
    
    for episode in range(TOTAL_EPISODES):
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while not env.done:
            # Get action mask
            action_mask = env.valid_action_mask()
            
            # Get action from agent
            action_idx = agent.get_action(obs, action_mask)

            # Take step in environment
            next_obs, reward, done, truncated, info = env.step(action_idx)
            
            # Store experience
            agent.remember(obs, action_idx, reward, next_obs, done or truncated)
            
            # Train agent
            if len(agent.memory) > BATCH_SIZE:
                loss = agent.replay(BATCH_SIZE)
                if loss is not None:
                    losses.append(loss)
            
            episode_reward += reward
            episode_length += 1
            obs = next_obs
            
            if done or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Update target network
        if episode % UPDATE_TARGET_FREQ == 0:
            agent.update_target_network()
        
        # Logging
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])
            avg_loss = np.mean(losses[-100:]) if losses else 0
            
            print(f"Episode {episode:6d} | "
                  f"Avg Reward: {avg_reward:8.2f} | "
                  f"Avg Length: {avg_length:6.1f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Loss: {avg_loss:.4f}")
            
            # Tensorboard logging
            writer.add_scalar('Training/Episode_Reward', episode_reward, episode)
            writer.add_scalar('Training/Average_Reward', avg_reward, episode)
            writer.add_scalar('Training/Episode_Length', episode_length, episode)
            writer.add_scalar('Training/Epsilon', agent.epsilon, episode)
            if losses:
                writer.add_scalar('Training/Loss', avg_loss, episode)
        
        # Save model
        if episode % SAVE_FREQ == 0 and episode > 0:
            agent.save(f"{model_dir}/dqn_episode_{episode}.pt")
            print(f"Model saved at episode {episode}")
    
    # Save final model
    agent.save(f"{model_dir}/dqn_final.pt")
    writer.close()
    
    print("Training completed!")
    print(f"Models saved in: {model_dir}")
    print(f"Logs saved in: {log_dir}")
    
    return agent

def main():
    # Test environment setup
    env = DominoEnv()
    obs, _ = env.reset()
    print(f"Environment observation shape: {obs.shape}")
    print(f"Environment action space: {env.action_space}")
    
    # Start training
    trained_agent = train_dqn_agent()
    
    print(f"Training complete! Final epsilon: {trained_agent.epsilon:.3f}")

if __name__ == "__main__":
    main()
