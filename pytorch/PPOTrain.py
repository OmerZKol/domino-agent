import torch
import numpy as np
import os
import time
from torch.utils.tensorboard import SummaryWriter
from DominoEnv import DominoEnv
from pytorch_agent import PPOAgent

def train_pytorch_agent():
    # Hyperparameters
    TOTAL_EPISODES = 10000
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 64
    N_EPOCHS = 10
    GAMMA = 0.99
    CLIP_RANGE = 0.2
    VALUE_COEF = 0.5
    ENTROPY_COEF = 0.01
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create directories
    model_dir = f"pytorch_models/PPO/{int(time.time())}/"
    log_dir = f"pytorch_logs/PPO/{int(time.time())}/"
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Initialize environment
    env = DominoEnv()
    obs, _ = env.reset()
    
    # Get observation and action space dimensions
    observation_dim = env.get_observation_space_size()  
    action_dims = 56
    # action_dims = [7, 7, 2]  # From environment definition

    
    print(f"Observation dimension: {observation_dim}")
    print(f"Action dimensions: {action_dims}")

    # Initialize agent
    agent = PPOAgent(
        observation_dim=observation_dim,
        action_dims=action_dims,
        lr=LEARNING_RATE,
        gamma=GAMMA,
        eps_clip=CLIP_RANGE,
        k_epochs=N_EPOCHS,
        value_coef=VALUE_COEF,
        entropy_coef=ENTROPY_COEF,
        device=device
    )
    
    # Initialize tensorboard writer
    writer = SummaryWriter(log_dir)
    
    # Training loop
    step_count = 0
    episode_reward = 0
    episode_length = 0
    episode_rewards = []
    episode_lengths = []
    
    obs, _ = env.reset()
    
    print("Starting training...")
    
    # while step_count < TOTAL_TIMESTEPS:
    for episode in range(TOTAL_EPISODES):
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Collect experience
        # for _ in range(min(UPDATE_FREQUENCY, TOTAL_TIMESTEPS - step_count)):
        while not env.done:
            # Get action mask
            action_mask = env.valid_action_mask()
            
            # Get action from agent
            action_idx, flat_action, log_prob, value = agent.get_action(obs, action_mask)
            
            # Take step in environment
            next_obs, reward, done, truncated, info = env.step(action_idx)
            
            # Store experience
            agent.remember(
                state=obs,
                action=flat_action[0],
                reward=reward,
                log_prob=log_prob[0],
                value=value[0],
                done=done,
                action_mask=action_mask
            )
            
            episode_reward += reward
            episode_length += 1
            step_count += 1
            obs = next_obs
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Log episode metrics
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])

            print(f"Episode {episode:6d} | "
                  f"Step {step_count:6d} | "
                  f"Avg Reward: {avg_reward:8.2f} | "
                  f"Avg Length: {avg_length:6.1f}")

            writer.add_scalar('Training/Average_Reward', avg_reward, episode)
            writer.add_scalar('Training/Episode_Reward', episode_reward, episode)
            writer.add_scalar('Training/Episode_Length', episode_length, episode)

        episode_reward = 0
        obs, _ = env.reset()
        
        # Update agent
        if len(agent.states) > 0:
            # Get final value for GAE computation
            if not (done or truncated):
                action_mask = env.valid_action_mask()
                with torch.no_grad():
                    # _, _, _, final_value = agent.get_action(obs, action_mask)
                    # final_value = final_value[0]
                    final_value = agent.network.get_value(torch.FloatTensor(obs).unsqueeze(0)).item()
            else:
                final_value = 0
            
            # Update agent
            losses = agent.update(next_value=final_value)
            
            # Log losses
            writer.add_scalar('Loss/Actor_Loss', losses['actor_loss'], step_count)
            writer.add_scalar('Loss/Value_Loss', losses['value_loss'], step_count)
            writer.add_scalar('Loss/Entropy_Loss', losses['entropy_loss'], step_count)
            writer.add_scalar('Loss/Total_Loss', losses['total_loss'], step_count)
        
        # Save model periodically
        if episode % 10000 == 0:
            agent.save(f"{model_dir}/model_{episode}.pt")
            print(f"Model saved at episode {episode}")

    # Save final model
    agent.save(f"{model_dir}/final_model.pt")
    writer.close()
    
    print("Training completed!")
    print(f"Models saved in: {model_dir}")
    print(f"Logs saved in: {log_dir}")

def main():
    # Test environment first
    env = DominoEnv()
    obs, _ = env.reset()
    print(f"Environment observation shape: {obs.shape}")
    print(f"Environment action space: {env.action_space}")
    
    # Start training
    train_pytorch_agent()

if __name__ == "__main__":
    main()
