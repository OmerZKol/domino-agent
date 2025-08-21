import torch
import numpy as np
import gymnasium as gym
from DominoEnv import DominoEnv
from sb3_contrib.common.wrappers import ActionMasker
from pytorch_agent.ppo_agent import PPOAgent
from pytorch_agent.dqn_agent import DQNAgent
from pytorch_agent.networks import MaskableActorCritic
import argparse
import os
import glob

def mask_fn(env: gym.Env) -> np.ndarray:
    return env.valid_action_mask()

def load_pytorch_model(model_path, env, model_type="PPO"):
    """Load a trained PyTorch model"""
    # Get observation and action space info
    obs_space = env.get_observation_space_size()
    action_space = 56
    # Create the network
    # network = MaskableActorCritic(obs_space, action_space)

    # Create agent (we don't need the full agent for testing, just the network) lr doesn't matter for testing
    if(model_type == "PPO"):
        agent = PPOAgent(observation_dim=obs_space, action_dims=action_space, lr=1e-4)
    elif(model_type == "DQN"):
        agent = DQNAgent(state_size=obs_space, action_size=action_space, lr=1e-4)
        agent.epsilon = 0.0  # No random actions for testing

    # Load the saved model
    agent.load(model_path)
    
    return agent

def find_latest_model(models_dir="pytorch_models"):
    """Find the latest trained model"""
    if not os.path.exists(models_dir):
        print(f"Models directory '{models_dir}' not found!")
        return None
    
    # Find all model files
    model_files = glob.glob(os.path.join(models_dir, "**", "*.pt"), recursive=True)
    
    if not model_files:
        print(f"No .pt model files found in '{models_dir}'!")
        return None
    
    # Get the latest model
    latest_model = max(model_files, key=os.path.getctime)
    print(f"Found latest model: {latest_model}")
    return latest_model

def test_pytorch_agent(model_path=None, target_score=61, num_games=1000, model_type="PPO", verbose=True):
    """Test a trained PyTorch agent"""
    
    # Setup environment
    test_env = DominoEnv()

    # Load model
    if model_path is None:
        model_path = find_latest_model()
        if model_path is None:
            print("No model found! Please train a model first or specify a model path.")
            return
    
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return
    
    print(f"Loading model from: {model_path}")
    try:
        agent = load_pytorch_model(model_path, test_env, model_type=model_type)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Test the agent
    scores = []
    histories = []
    wins = 0
    losses = 0
    
    print(f"\nTesting agent for {num_games} games (target score: {target_score})")
    print("=" * 50)
    
    for i in range(num_games):
        obs, info = test_env.reset()
        test_env.target_score = target_score
        while not test_env.done:
            # Get action masks
            action_masks = test_env.valid_action_mask()
            
            # Get action from agent
            with torch.no_grad():
                if model_type == "DQN":
                    action = agent.get_action(obs, action_masks, deterministic=True)
                else:
                    action, flat_action, log_prob, value = agent.get_action(obs, action_masks, deterministic=True)
            # Step environment
            obs, reward, done, trunc, info = test_env.step(action)
        
        # Record results
        game_score = info["score"]
        scores.append(game_score)
        histories.append(info["history"])
        # Count wins/losses
        if (game_score[0] > game_score[1]) and game_score[0] == target_score:
            wins += 1
        elif (game_score[0] < game_score[1]) and game_score[1] == target_score:
            losses += 1
        
        # Progress update
        if verbose and (i + 1) % 100 == 0:
            current_win_rate = wins / (wins + losses) * 100 if (wins + losses) > 0 else 0
            print(f"Games: {i+1:4d} | Wins: {wins:3d} | Losses: {losses:3d} | Win Rate: {current_win_rate:.1f}%")
    
    # Final results
    total_decided_games = wins + losses
    win_rate = wins / total_decided_games * 100 if total_decided_games > 0 else 0
    
    print("\n" + "=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)
    print(f"Total games played: {num_games}")
    print(f"Games reaching target score: {total_decided_games}")
    print(f"Agent wins: {wins}")
    print(f"Agent losses: {losses}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Inconclusive games: {num_games - total_decided_games}")
    
    # Score statistics
    agent_scores = [score[0] for score in scores]
    opponent_scores = [score[1] for score in scores]
    
    print(f"\nScore Statistics:")
    print(f"Agent average score: {np.mean(agent_scores):.2f} ± {np.std(agent_scores):.2f}")
    print(f"Opponent average score: {np.mean(opponent_scores):.2f} ± {np.std(opponent_scores):.2f}")
    
    return {
        'scores': scores,
        'histories': histories,
        'wins': wins,
        'losses': losses,
        'win_rate': win_rate,
        'total_games': num_games
    }

def compare_models(model_paths, target_score=61, num_games=100):
    """Compare multiple models"""
    print("Comparing multiple models...")
    print("=" * 60)
    
    results = {}
    for model_path in model_paths:
        print(f"\nTesting: {os.path.basename(model_path)}")
        print("-" * 40)
        result = test_pytorch_agent(model_path, target_score, num_games, verbose=False)
        results[model_path] = result
        print(f"Win Rate: {result['win_rate']:.2f}%")
    
    # Summary comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    for model_path, result in results.items():
        model_name = os.path.basename(model_path)
        print(f"{model_name:30s} | Win Rate: {result['win_rate']:6.2f}%")
    
    return results

def analyse_game_histories(histories, scores, num_examples=5):
    """Analyse some game histories"""
    print(f"\nAnalysing {num_examples} example games:")
    print("=" * 50)
    
    for i in range(min(num_examples, len(histories))):
        print(f"\nGame {i+1}:")
        print(f"Final Score: {scores[i]}")
        print(f"Game Length: {len(histories[i])} moves")
        print("Move History (first 10 moves):")
        for j, move in enumerate(histories[i][:10]):
            print(f"  Move {j+1}: {move}")
        if len(histories[i]) > 10:
            print(f"  ... and {len(histories[i]) - 10} more moves")

def main():
    print("Quick PyTorch Agent Test")
    print("=" * 30)
    
    # Find the latest model
    # model_path = find_latest_model(models_dir="pytorch_models/PPO/1755796540/")
    model_path = find_latest_model(models_dir="pytorch_models/dqn_models")

    if model_path:
        print(f"Testing model: {model_path}")
        # Quick test with 100 games
        results = test_pytorch_agent(
            model_path=model_path,
            target_score=10,
            num_games=1000,
            model_type="DQN",
            verbose=True
        )
        
        if results:
            print(f"\nQuick test complete!")
            print(f"Win rate: {results['win_rate']:.2f}%")
    else:
        print("No trained models found!")
        print("Train a model first using: python pytorch_train.py")

if __name__ == "__main__":
    main()