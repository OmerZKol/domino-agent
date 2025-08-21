import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical

class MaskableActorCritic(nn.Module):
    def __init__(self, observation_dim, action_dims, hidden_dim=256):
        super(MaskableActorCritic, self).__init__()
        
        self.observation_dim = observation_dim
        self.action_dims = action_dims
        self.total_actions = np.prod(action_dims)
        
        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (policy network)
        self.actor_head = nn.Linear(hidden_dim, self.total_actions)
        
        # Critic head (value network)
        self.critic_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        features = self.shared_net(x)
        
        # Get raw action logits
        action_logits = self.actor_head(features)
        
        # Get state value
        value = self.critic_head(features)
        
        return action_logits, value
    
    def get_action_and_value(self, x, action_mask=None, action=None):
        action_logits, value = self.forward(x)
        
        # Apply mask to logits (set masked actions to very negative values)
        if action_mask is not None:
            masked_logits = action_logits.clone()
            masked_logits[action_mask == 0] = -1e8
        else:
            masked_logits = action_logits
        
        # Create categorical distribution
        probs = F.softmax(masked_logits, dim=-1)
        dist = Categorical(probs)
        
        if action is None:
            action = dist.sample()
        
        return action, dist.log_prob(action), dist.entropy(), value
    
    def get_value(self, x):
        _, value = self.forward(x)
        return value
