import DominoGame
import numpy as np
from random import Random
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.ppo_mask import MaskablePPO

def convert_hand_for_agent(board, hand):
    domSet = DominoGame.domSet
    converted_hand = np.zeros(len(domSet))
    for i, domino in enumerate(hand):
        if domino in domSet:
            converted_hand[domSet.index(domino)] = 1
    return converted_hand

#right now just converts the 2 edge dominos
def convert_board_for_agent(board):
    if(board.history == []):
        return [0, 0], [0, 0] #if empty board
    l_dom = [board.d1[0]+1, board.d1[1]+1]
    r_dom = [board.d2[0]+1, board.d2[1]+1] 
    return l_dom, r_dom

from gymnasium.wrappers import FlattenObservation # type: ignore
class DominoEnv(gym.Env):
    def __init__(self):
        super(DominoEnv, self).__init__()
        self.random = Random()
        # array of all possible dominos
        self.domSet = DominoGame.domSet
        self.max_dominos = len(self.domSet) # 28 dominos

        #FOR NOW JUST SHOW EDGE DOMINOS!!! (easy temp solution)
        self.observation_space = spaces.Dict({
            #the current score
            'current score': spaces.Box(low=0, high=100, shape=(2,), dtype=np.float32),

            # Binary vector indicating which dominoes are in hand
            'hand': spaces.MultiBinary(self.max_dominos),

            # Current board ends
            'board_ends': spaces.Box(low=0, high=6, shape=(2,), dtype=np.int32),

            # Number of dominos on board
            'board_length': spaces.Box(low=0, high=self.max_dominos, shape=(1,), dtype=np.int32)
        })
        
        self.action_space = spaces.Discrete(self.max_dominos*2) # domino idx + which side to play
        
#         # The observation will be the game the agent can see
#         # this can be described both by Discrete and Box space
#         #domino, player that played it, turn played and also hand of player
#         #28 possible dominos(49 possible permutations)(use binary to encode flip),
#         #14 possible played locations/turns, 2 players, 
#         #28 possible dominos, 7 in hand
#         player_hand = spaces.Box(low=1, high=28, shape=(1, 7), dtype=np.int32)
#         #board = spaces
#         self.observation_space = spaces.Tuple((spaces.Discrete(28), spaces.Discrete(14), spaces.Discrete(7)))

#         def get_info(self):
#             return {"history": self.history, "player": self.player, "winner": self.winner}

    def get_observation_space_size(self):
        """Calculate the total size of the observation space"""
        score_size = 2  # Box shape=(2,) = 2 elements
        hand_size = self.max_dominos  # MultiBinary(28) = 28 elements
        board_ends_size = 2           # Box shape=(2,) = 2 elements
        board_length_size = 1         # Box shape=(1,) = 1 element
        total_size = score_size + hand_size + board_ends_size + board_length_size
        return total_size

    def get_agent_observation(self, board, hand):
        current_score = np.array(self.game_score, dtype=np.float32)/self.target_score #normalised score
        l_dom, r_dom = convert_board_for_agent(board)
        l_dom = np.array([l_dom[0]])/7 #leftmost number, normalised
        r_dom = np.array([r_dom[1]])/7 #rightmost number, normalised
        hand = convert_hand_for_agent(board, hand)
        board_length = np.array([len(board.history)], dtype=np.int32) / 28 #normalised
        observation = np.concatenate([current_score, hand, l_dom, r_dom, board_length])
        return observation

    def conv_agent_action_to_dom(self, hand, action):
        #convert action to corresponding domino
        if(action < self.max_dominos):
            side = "L"
            domino = self.domSet[action]
        else:
            side = "R"
            domino = self.domSet[action - self.max_dominos]
        #check domino is in hand
        if(not (DominoGame.flipIfNeeded(domino) in hand)):
            return "invalid"
        return (domino, side)
    
    #returns mask for the action space based on possible plays
    def valid_action_mask(self):
        if(self.board.history != []):
            possiblePlays = DominoGame.possPlays2(self.hand1, self.board)
        else:
            possiblePlays = DominoGame.allPlays(self.hand1)
        # possible plays is an array of tuples containing domino, side

        mask = np.zeros(self.max_dominos*2, dtype=np.int8)
        for i, play in enumerate(possiblePlays):
            domino, side = play
            domino_idx = self.domSet.index(domino)
            if side == "L":
                mask[domino_idx] = 1
            else:
                mask[domino_idx + self.max_dominos] = 1
        return mask

    #if the round is over, but not the game (no winner yet)
    def next_round(self):
        self.board = DominoGame.Board(0, 0, [])
        self.round_done = False
        self.invalid_num = 0

        self.player_turn = self.random.randrange(2)+1
        self.p1_blocked = False
        self.p2_blocked = False

        shuffled = self.random.sample(DominoGame.domSet, len(DominoGame.domSet))
        self.hand1 = shuffled[:self.hand_size]
        self.hand2 = shuffled[self.hand_size:self.hand_size*2]
        
    def reset(self, seed=None, options=None):
        #super.reset(seed=seed, options=options)
        self.prev_reward = 0
        self.round_done = False
        self.done = False
        self.invalid_num = 0
        
        self.hand_size = 7
        self.target_score = 10
        self.board = DominoGame.Board(0, 0, [])
        self.game_score = [0,0]
        self.history = []
        self.player = 1
        self.player_turn = self.random.randrange(2)+1
        self.played = False

        self.p1_blocked = False
        self.p2_blocked = False

        shuffled = self.random.sample(DominoGame.domSet, len(DominoGame.domSet))
        self.hand1 = shuffled[:self.hand_size]
        self.hand2 = shuffled[self.hand_size:self.hand_size*2]

        info = {}
        #if agent isnt first to play, then make other player do its play, so that reward isnt messed up (trust me)
        if(self.player_turn != self.player):
            observation, reward, self.done, truncated, info = self.step(self.action_space.sample())

        observation = self.get_agent_observation(self.board, self.hand1)
        # observation = np.concatenate((agent_board_l, agent_board_r, agent_hand))
        #print(observation)
        #observation = np.array(observation)

        return observation, {}

    def step(self, action):
        score = 0
        reward = 0
        #if either player blocked turn becomes next players'
        if ((self.player_turn == 1) & self.p1_blocked):
            reward -= 1
            self.player_turn = 2
        if ((self.player_turn == 2) & self.p2_blocked):
            reward += 1
            self.player_turn = 1

        #get chosen move by player (domino, end) and play it
        if (self.player_turn == self.player):
            self.played = True
            move = self.conv_agent_action_to_dom(self.hand1, action)
            #tries doing a move for a domino that is not in hand
            if(move == "invalid"):
                self.invalid_num += 1
                reward -= 2
            else:
                if(self.board.history != []):
                    # possiblePlays = DominoGame.possPlays2Flipped(self.hand1, self.board)
                    possiblePlays = DominoGame.possPlays2(self.hand1, self.board) #agent cant flip right now
                else:
                    possiblePlays = DominoGame.allPlays(self.hand1)
                #check if chosen move is valid and play if it is (domino is in hand and in possiblePlays)
                if((DominoGame.domInHand(DominoGame.flipIfNeeded(move[0]), self.hand1)) and (move in possiblePlays)):
                    DominoGame.playDom(self.player_turn, move[0], self.board, move[1])
                    self.hand1.remove(DominoGame.flipIfNeeded(move[0]))
                    score = DominoGame.scoreBoard(self.board, (bool(self.hand1)))
                    if((self.game_score[0] + score) <= self.target_score):
                        self.game_score[0] += score
                        reward += score*2
                        self.prev_reward = reward
        
                    self.player_turn = (self.player_turn % 2) + 1
                    self.p2_blocked = DominoGame.blocked(self.hand2, self.board)
                    if (DominoGame.roundDone(self.game_score, self.target_score, self.p1_blocked, self.p2_blocked)):
                        self.round_done = True
                        if(DominoGame.gameDone(self.game_score, self.target_score)):
                            self.done = True
                    if(self.p2_blocked):
                        reward += 1
                    #after p1 valid move, p2 does move if not blocked and game/round not finished
                    if(not self.p2_blocked and not self.round_done):
                        self.board, self.hand2, score = DominoGame.makeMove(DominoGame.randomPlayer, self.player_turn, self.hand2, self.board, self.game_score)
                        if((self.game_score[1] + score) <= self.target_score):
                            self.game_score[1] += score
                        self.player_turn = (self.player_turn % 2) + 1
                #rl agent tries doing a move that cannot be done with that domino
                else:
                    self.invalid_num += 1
                    reward -= 1
        #basically now only called at start of game if turn isnt agents'
        else: 
            self.board, self.hand2, score = DominoGame.makeMove(DominoGame.randomPlayer, self.player_turn, self.hand2, self.board, self.game_score)
            if((self.game_score[1] + score) <= self.target_score):
                self.game_score[1] += score
            self.player_turn = (self.player_turn % 2) + 1

        self.p1_blocked = DominoGame.blocked(self.hand1, self.board)
        self.p2_blocked = DominoGame.blocked(self.hand2, self.board)

        score_difference = self.game_score[0] - self.game_score[1]
        reward += score_difference

        if (DominoGame.roundDone(self.game_score, self.target_score, self.p1_blocked, self.p2_blocked)):
            self.round_done = True
            if(DominoGame.gameDone(self.game_score, self.target_score)):
                self.done = True
        
        if(self.done):
            #agent lost
            if(self.game_score[0] < self.game_score[1]):
                reward -= 50
            #agent won
            else:
                reward += 50
        
        #too many invalid moves will exit game
        if(self.invalid_num > 10):
            self.done = True
            print("too many invalid moves")

        #if round is over but not game, reset board and hands for next round
        if(self.round_done & (not self.done)):
            self.next_round()
        
        #if p1 is blocked and the game is not done, call step and it is p2 turn, this is so p1 doesnt needlessly generate
        #actions that it cannot do while p2 makes its move(s)
        if ((self.player_turn == 1) and self.p1_blocked and (not self.round_done) and (not self.p2_blocked)):
            reward -= 1
            self.player_turn = 2
            observation, reward, self.done, truncated, info = self.step(action)
        
        if((not self.played) and self.done):
            self.reset()

        info = {"score":self.game_score, "history":self.board.history}
        truncated = False
        # reward

        observation = self.get_agent_observation(self.board, self.hand1)

        return (observation, reward, self.done, truncated, info)
