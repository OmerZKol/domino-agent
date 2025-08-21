# Domino Agent - Reinforcement Learning

This project implements a reinforcement learning agent for playing dominoes using both Stable-Baselines3 and PyTorch implementations.

## Overview
- Contains a custom 3&5 Domino environment to train a RL agent
- Training environment made using gymnasium
- Agent can be trained with both stable baseline3 and PyTorch
- Contains code to train and evaluate the agent
- Contains some pre-trained models and their training logs

## Two Implementations

### 1. Stable-Baselines3 (Original)
- Uses `sb3_contrib.ppo_mask.MaskablePPO`
- Action masking for invalid moves
- Easy to use
- Main Files: `TrainAgent.py`, `TestAgent.py`

### 2. PyTorch (New)
- Custom PPO and DQN implementation
- Far more control over agents and training process
- More customisable and research-friendly
- Main Files: `pytorch/PPOTrain.py`, `pytorch/DQNTrain.py`, `pytorch/TestAgent.py`

## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### PyTorch Implementation

1. **Train Agent:**
```bash
python pytorch/PPOTrain.py
```
or
```bash
python pytorch/DQNTrain.py
```

3. **Test Trained Agent:**
```bash
python pytorch/TestAgent.py
```

4. **Monitor Training:**
```bash
tensorboard --logdir pytorch/pytorch_logs/
```

### Stable-Baselines3 Implementation

1. **Train Agent:**
```bash
python TrainAgent.py
```

2. **Test Agent:**
```bash
python TestAgent.py
```

## Environment Details

- **Observation Space:** 46-dimensional vector
  - Board state (4 values): left/right domino edges
  - Possible plays (42 values): encoded domino-side pairs
  
- **Action Space:** MultiDiscrete([7, 7, 2])
  - First 7: left domino value (0-6)
  - Second 7: right domino value (0-6)  
  - 2: side to play on (0=left, 1=right)

- **Action Masking:** Prevents invalid moves during training

## Key Features

- **3-5 Domino Variant:** Uses dominoes from (0,0) to (6,6)
- **Scoring System:** Points for plays that sum to multiples of 3 or 5
- **Action Masking:** Only valid moves are allowed
- **Opponent:** Random player for training and testing

## Model Performance

Recent trained models achieve:
- ~60-65% win rate against random player (target score 61)
- ~54% win rate against random player (target score 10)

## Converting from SB3 to PyTorch

The PyTorch implementation provides the same functionality as SB3 but with:
- More transparency in the training process
- Easier customization of network architectures
- Better integration with research workflows
- Educational value for understanding PPO/DQN

## Files Description

### Core Game Files
- `DominoGame.py`: Game logic, board state, scoring
- `DominoEnv.py`: Gymnasium environment wrapper

### Stable-Baselines3 Files  
- `TrainAgent.py`: Training with MaskablePPO
- `TestAgent.py`: Testing trained agents
- `ContinueTrainingAgent.py`: Resume training

### PyTorch Files
- `pytorch/PPOTrain/`: PyTorch PPO training script
- `pytorch/DQNTrain.py`: PyTorch DQN training script
- `pytorch/TestAgent.py`: Testing script with win rate calculation

### Utility Files
- `quick_test.py`: Verify installation and basic functionality
- `model_comparison.py`: Compare SB3 and PyTorch architectures
- `utils/`: Helper functions and utilities

## Installation
Install dependencies using:
```bash
pip install -r requirements.txt
```

## View Logs
Run tensorboard to view training logs:
```bash
tensorboard --logdir logs          # For SB3 models
tensorboard --logdir pytorch/pytorch_logs  # For PyTorch models
```

## Contributing

Feel free to:
- Improve the neural network architectures
- Experiment with different hyperparameters
- Add new training algorithms
- Enhance the evaluation metrics

## License

This project is open source. See individual files for specific licensing information.
