import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from .networks import MaskableActorCritic

class PPOAgent:
    def __init__(
        self,
        observation_dim,
        action_dims,
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2,
        k_epochs=4,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        device='cpu'
    ):
        self.device = device
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # Initialize network
        self.network = MaskableActorCritic(observation_dim, action_dims).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # Storage for training data
        self.clear_memory()
        
    def clear_memory(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
        self.action_masks = []
        
    def remember(self, state, action, reward, log_prob, value, done, action_mask):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        # Store as scalar value to avoid tensor creation warning
        self.values.append(float(value))
        self.dones.append(done)
        self.action_masks.append(action_mask)
        
    def get_action(self, state, action_mask=None, deterministic=False):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if action_mask is not None:
                mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
            else:
                mask_tensor = None
                
            if deterministic:
                # For evaluation, use the most probable action
                action_logits, value = self.network(state_tensor)
                if mask_tensor is not None:
                    action_logits[mask_tensor == 0] = -1e8
                action = torch.argmax(action_logits, dim=-1)
                log_prob = torch.zeros(1)
            else:
                action, log_prob, entropy, value = self.network.get_action_and_value(
                    state_tensor, mask_tensor
                )
            
            # Convert to multi-discrete action for environment
            # multi_action = self.network.convert_action_to_multi_discrete(action)
            
        return action[0], action.cpu().numpy(), log_prob.cpu().numpy(), value.cpu().numpy()
    
    def compute_gae(self, next_value=0):
        """Compute Generalized Advantage Estimation"""
        advantages = []
        gae = 0
        
        # Convert to tensors more efficiently
        rewards = torch.FloatTensor(self.rewards).to(self.device)
        values = torch.FloatTensor(self.values).to(self.device)
        dones = torch.FloatTensor(self.dones).to(self.device)
        
        # Ensure values is at least 1D
        if values.dim() == 0:
            values = values.unsqueeze(0)
        
        # Add next_value to values for GAE computation
        next_value_tensor = torch.FloatTensor([next_value]).to(self.device)
        values_with_next = torch.cat([values, next_value_tensor])

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values_with_next[t + 1] * (1 - dones[t]) - values_with_next[t]
            gae = delta + self.gamma * 0.95 * (1 - dones[t]) * gae  # lambda = 0.95
            advantages.insert(0, gae)
            
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, next_value=0):
        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value)
        
        # Normalize advantages (handle single value case)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            # If only one advantage, just center it
            advantages = advantages - advantages.mean()
        
        # Convert lists to tensors
        old_states = torch.FloatTensor(np.array(self.states)).to(self.device)
        old_actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
        old_action_masks = torch.FloatTensor(np.array(self.action_masks)).to(self.device)
        
        # PPO update
        for _ in range(self.k_epochs):
            # Get current policy predictions
            action_logits, values = self.network(old_states)
            
            # Apply action masks
            masked_logits = action_logits.clone()
            masked_logits[old_action_masks == 0] = -1e8
            
            # Check for NaN values and handle them
            if torch.isnan(masked_logits).any():
                print("Warning: NaN detected in logits, replacing with uniform distribution")
                masked_logits = torch.ones_like(masked_logits)
                masked_logits[old_action_masks == 0] = -1e8
            
            # Compute new log probabilities and entropy
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_log_probs = dist.log_prob(old_actions)
            entropy = dist.entropy()
            
            # Compute ratio for PPO
            ratios = torch.exp(new_log_probs - old_log_probs)
            
            # Compute surrogate losses
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Compute value loss (ensure shapes match)
            values_flat = values.view(-1)
            returns_flat = returns.view(-1)
            value_loss = nn.MSELoss()(values_flat, returns_flat)
            
            # Compute entropy bonus
            entropy_loss = -entropy.mean()
            
            # Total loss
            total_loss = actor_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
            
            # Update network
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
            self.optimizer.step()
        
        # Clear memory
        self.clear_memory()
        
        return {
            'actor_loss': actor_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def save(self, filepath):
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, filepath)
    
    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
