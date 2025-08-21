import numpy as np
import random
import torch
from torch import nn, optim
from torch.nn import functional as F
from collections import deque, namedtuple

class DQNNetwork(nn.Module):
    """Deep Q-Network for domino agent"""
    def __init__(self, input_size, hidden_size=128, output_size=56):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        return x

class DQNAgent:
    """DQN Agent for domino playing"""
    def __init__(self, state_size, action_size=56, lr=0.001, policy="epsilon_greedy"):
        self.policy = policy
        self.state_size = state_size
        self.action_size = action_size  # 28 dominoes * 2 sides = 56 actions
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_decay = 0.999
        self.epsilon_min = 0.01
        self.tau = 50
        self.tau_decay = 0.995
        self.tau_min = 1.0
        self.learning_rate = lr
        self.gamma = 0.99  # Discount factor
        
        # Neural networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DQNNetwork(state_size, 128, self.action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, 128, self.action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Copy weights to target network
        self.update_target_network()

    def get_action(self, state, action_mask, deterministic=False):
        if(self.policy == "epsilon_greedy"):
            action =  self.epsilon_greedy_action(state, action_mask)
        else:
            action = self.softmax_action(state, action_mask)

        return action

    def epsilon_greedy_action(self, state, action_mask):
        """Select action using epsilon-greedy policy with action masking"""
        if np.random.random() <= self.epsilon:
            # Random action from valid actions
            valid_actions = np.where(action_mask == 1)[0]
            action_idx = np.random.choice(valid_actions) if valid_actions.size > 0 else 0
        else:
            # Greedy action
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            
            # Apply action mask (set invalid actions to very negative values)
            masked_q_values = q_values.clone()
            masked_q_values[0, action_mask == 0] = float('-inf')
            
            action_idx = masked_q_values.argmax().item()
        return action_idx

    def softmax_action(self, state, action_mask=None):
        """Choose action using softmax policy with action masking"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        
        # Apply action mask
        mask_tensor = torch.FloatTensor(action_mask).to(self.device)
        q_values = q_values + (mask_tensor - 1) * 1e9
        #scale using tau
        scaled_values = q_values / self.tau

        action_probs = F.softmax(scaled_values, dim=1)
        action_idx = torch.multinomial(action_probs, num_samples=1).item()
        return action_idx

    def remember(self, state, action_idx, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action_idx, reward, next_state, done))
    
    def replay(self, batch_size=32):
        """Train the model on a batch of experiences"""
        if len(self.memory) < batch_size:
            return
        
        batch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.decay()  # Decay epsilon and tau after each training step
            
        return loss.item()
    
    def decay(self):
        """Decay epsilon/tau value"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon, self.epsilon_min)
        if self.tau > self.tau_min:
            self.tau *= self.tau_decay
            self.tau = max(self.tau, self.tau_min)

    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, filepath):
        """Save the model"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'tau': self.tau,
        }, filepath)
    
    def load(self, filepath):
        """Load a saved model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.tau = checkpoint['tau']