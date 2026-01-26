"""
File: snakeAgents.py
Author: Jakob Garcia
Description: This file is used to implement the logic for several different agents that 
will play the game snake, so that comparisons can be made between different algorithms.
Currently, the following algorithms/agents are implemented:
 - Randomly chose a valid move
 - A* search
 - Q-learning (tabular)
 - Approximate Q-learning (tabular)
 - Deep Q-learning
 - planning + learning hybrid (deep Q + A*)
"""
import random
import pickle
from snake import Directions
from util import PriorityQueue
from collections import deque
import numpy as np
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import keras

def manhattan_distance(start_coords, target_coords) -> int:
    """
    Calculates the distance between two points in a grid-like path.
    Parameters:
        - start_coords: a starting coordinate pair
        - target_coords: an ending coordinate pair
    Returns: the sum of the absolute differences between the coordinates of the points.
    """
    return abs(start_coords[0] - target_coords[0]) + abs(start_coords[1] - target_coords[1])


class RandomAgent:
    """
    This class represents the agent who will randomly choose where to move next, but
    will avoid moves that would end the game in the next state if it can help it. This means
    it will avoid running into walls or itself if there any other valid moves. 
    """
    def __init__(self, start_state):
        """
        Initialize the random agent with the starting state of the game
        Parameters: start_state is a Grid object 
        """
        self._game_state = start_state

    def is_goal_state(self) -> bool:
        return self._game_state.has_won()

    def get_successors(self) -> str:
        """
        This function returns the action that will lead to a successor state. Since this agent acts randomly and we aren't 
        concerned with building a path, it simply evaluates all possible moves it can make, and randomly chooses
        one that won't result in an immediate game over. If there is no move that can avoid running into an obstacle
        choose a random direction and move there.
        Returns: a value of the Directions enum, indicating a direction to move in the form a char
        """
        successors = []
        body_coords = self._game_state.get_body_coords()
        body_no_tail = body_coords[:-1]
        curr_pos = body_coords[0]
        max_coord = self._game_state.get_size()+1

        for action in Directions.DIRECTIONS:
            next_pos = Directions.update_position(curr_pos, action)
            if max_coord <= next_pos[0] or next_pos[0] < 1 or max_coord <= next_pos[1] or next_pos[1] < 1:
                continue 
            elif next_pos in body_no_tail or (len(body_coords) == 2 and next_pos == body_coords[-1]):
                continue
            successors.append(action)

        if successors == []:  # If there were no options that avoided collisions, do a default action
            return random.choice(Directions.DIRECTIONS)
        return random.choice(successors) # return a random action
    

class AStarSearchAgent:
    """
    This class represents an agent that uses the A* search algorithm to find a set of actions 
    that lead to a fruit.
    """
    def __init__(self, game_state):
        self._game_state = game_state
        self._fruit_coords = game_state.get_fruit_coords()

    def is_goal_state(self) -> bool:
        return self._game_state.has_won()
    
    def is_subgoal_state(self, state) -> bool:
        """
        Returns whether this search state is a subgoal state of the problem. For this search
        agent, that is whether we have reached the current fruit on the board
        Parameters: state is tuple of x,y coordinates of where the snake head currently is.
        """
        return state == self._fruit_coords

    def update_fruit_coords(self):
        """
        Set the new coordinates of where the next fruit is.
        """
        self._fruit_coords = self._game_state.get_fruit_coords()

    def get_successors(self, body_coords) -> list[tuple[int, int]]:
        """
        Determine the successors of a given state. Only moves that do not result in the game ending
        are considered. 
        Parameters: body_coords is a tuple of coordinates indicating the state
        Returns: a list of valid successors represented as tuples of coordinate, action pairs
        """
        successors = []
        curr_pos = body_coords[0]
        body_no_tail = list(body_coords)[:-1]
        max_coord = self._game_state.get_size()+1
        for action in Directions.DIRECTIONS:
            next_pos = Directions.update_position(curr_pos, action)
            # ignore moves that hit walls or are out of bounds. Also ignore if a move will run into a body part
            if max_coord <= next_pos[0] or next_pos[0] < 1 or max_coord <= next_pos[1] or next_pos[1] < 1:
                continue 
            elif next_pos in body_no_tail or (len(body_coords) == 2 and next_pos == body_coords[-1]):
                continue
            successors.append( (next_pos, action) )

        return successors

    def get_cost_of_actions(self, action: str, curr_pos: deque) -> int:
        """
        Given an action, return the cost associated with executing said action. 
        Parameters: 
            - action is a string (value of the Direction enum class)
            - curr_pos is a deque that contains the coords of the snake body
        Returns: the cost associated with that particular action
        """
        body_no_tail = list(curr_pos)[:-1]
        max_coord = self._game_state.get_size()+1

        next_pos = Directions.update_position(curr_pos[0], action) # update the x or y value depending on the action
        if max_coord <= next_pos[0] or next_pos[0] < 1 or max_coord <= next_pos[1] or next_pos[1] < 1:
            return 999999 
        if next_pos in body_no_tail or (len(curr_pos) == 2 and next_pos == curr_pos[-1]):
            return 999999
        return 1

    def aStar_search(self):
        """
        Search the node that has the lowest combined cost and heuristic first in order to find fruits. If the fruit is determined to be 
        unreachable in the current starting state, the agent will instead search for the tail if available in order to hopefully open up
        a path to the fruit again
        Parameters: None
        Returns: a list of the actions to take to reach the specified goal (fruit or tail)        
        """
        heuristic = manhattan_distance # alias the heuristic and cost functions
        cost = self.get_cost_of_actions
        start = self._game_state.get_body_coords()

        last_path = []
        queue = PriorityQueue()
        # push successor info and a list to keep track of individual paths    
        #              state, path, cost           cost + heuristic (as the priority)
        queue.update((deque(start), [], 0), (0 + heuristic(start[0], self._fruit_coords))) 
        explored = set()
        while not queue.is_empty():
            state, path, cst = queue.dequeue()

            if tuple(state) in explored: # ignore states already explored
                continue
            elif self.is_subgoal_state(state[0]): # whether a fruit has been reached
                return path

            explored.add(tuple(state))
            for next, action in self.get_successors(state):
                next_state = state.copy()
                next_state.appendleft(next)
                next_state.pop()
                if tuple(next_state) not in explored:
                    new_cst = cost(action, state)
                    queue.update((next_state, path+[action], cst+new_cst), new_cst + heuristic(next_state[0], self._fruit_coords  ))
            last_path = path

        # If no path was found, make a random move and end the game.
        return last_path + [random.choice(Directions.DIRECTIONS)]


class QLearningAgent:
    """
    This class represents an agent that uses Q-learning in order to determine which actions would best result
    in fulfilling its goals. It undergoes training episodes in order to learn, and then can be used to perform what
    it has learned.
    """
    def __init__(self, game_state, num_training=10000, epsilon=1, alpha=0.3, gamma=0.7, decay=0.9997, 
                 verbose=True, print_rate=100):
        """
        Initialize the Q-learning agent. 
        Parameters:
            - alpha : the learning rate
            - epsilon: the exploration rate
            - gamma: discount factor
            - num_training: number of training episodes
            - decay: epsilon decay rate
            - verbose: whether to print number of completed episodes during training
            - print_rate: the rate at which prints happen if verbose is True
        """
        self.num_training = num_training
        self.epsilon = epsilon
        self._epsilon_backup = self.epsilon
        self.alpha = alpha
        self.discount = gamma
        self.decay = decay
        self.verbose = verbose
        self.print_rate = print_rate
        self._game_state = game_state
        self._last_fruit_coords = game_state.get_fruit_coords()
        self._q_table = {}
        self._loops = set() # keep track of if repetitive moves are being made
        self._move_count = 0
        self._loop_tolerance = self._game_state.get_size()

    def get_game_state(self) -> tuple[int]:
        return (tuple(self._game_state.get_body_coords()), self._game_state.get_fruit_coords())
    
    def is_goal_state(self) -> bool:
        return self._game_state.has_won()
    
    def get_Qvalue(self, state, action) -> float:
        """
        Returns the Q value for a given state and action. Default value of 0 is returned
        if the state has not been encountered before
        """
        return self._q_table.get((state, action), 0)

    def compute_value(self, state) -> float:
        """
        Compute the maximum value of a state based on the Q values for each action
        Parameters: state is a collection of coordinates representing the positions the snake occupies, and the current fruit position
        Returns: the maximum value of the state
        """
        value = []
        for action in self.get_legal_actions(state[0][0]): 
          value.append(self.get_Qvalue(state, action))
        return max(value) if value != [] else 0

    def compute_best_action(self, state):
        """
        Compute the best action that can be done at a given state. The best action corresponds to the best Q value
        Parameter: state is a collection of coordinates representing the positions the snake occupies, and the current fruit position
        Returns: a string of the best action to take at the position
        """
        max_value = self.compute_value(state)
        actions = []
        for action in self.get_legal_actions(state[0][0]): 
            if self.get_Qvalue(state, action) == max_value:
                actions.append(action)
        return random.choice(actions) if actions != [] else random.choice(Directions.DIRECTIONS)

    def get_action(self, state):
        """
        Get the action that should be taken at the given state. Based on the epsilon parameter, a random move may be made
        to encourage exploration.
        Parameters: state is a collection of coordinates representing the positions the snake occupies, and the current fruit position
        Returns:  a string of the action to take at the position
        """
        if random.random() < self.epsilon: 
            action = random.choice(self.get_legal_actions(state[0][0])) 
        else:
            action = self.compute_best_action(state)
        return action
        
    def take_action(self, state, action):
        """
        A transition function that moves the snake and computes the rewards from moving from
        one state to the next. It also tracks whether the agent is moving in loops, and tries to break that movement
        Parameters: 
            - state: a collection of coordinates representing the positions the snake occupies, and the current fruit position
            - action: a string representing the action to be executed 
        Returns: a tuple of the next state, the reward from moving to the new state, and whether the end of the game has been reached
        """
        changed_move = False
        if self._move_count > self._game_state.get_size(): # Track if the agent is making repetitive moves in loops
            old_size = len(self._loops)
            self._loops.add((state, action))
            if len(self._loops) == old_size: # if a move is repeated, decrease the tolerance 
                self._loop_tolerance -= 1
            if self._loop_tolerance <= 0: # make a random move to hopefully exit the loop
                actions = [direc for direc in self.get_legal_actions(state[0][0]) if direc != action]
                if actions != []:
                    action = random.choice(actions)
                    self._loop_tolerance = self._game_state.get_size()
                    changed_move = True
            
        valid_move = self._game_state.move_snake(action)
        if not valid_move and not self._game_state.has_won(): # Penalize collisions 
            reward = -200  
            game_over = True
            return state, reward, game_over
        
        next_state = self.get_game_state()
        if self._game_state.has_won():
            reward = 200
            game_over = True
            self._move_count = 0
            self._loops = set()
            self._loop_tolerance = self._game_state.get_size()
            return next_state, reward, game_over
        elif next_state[0][0] == self._last_fruit_coords: # reward eating a fruit
            reward = 100
            self._last_fruit_coords = self._game_state.get_fruit_coords()
            self._move_count = 0
            self._loops = set()
            self._loop_tolerance = self._game_state.get_size()
        else:
            # if a random move kept us in a loop, try again.
            if changed_move and (next_state, self.compute_best_action(next_state)) in self._loops:
                self._loop_tolerance = 0
            reward = -25  # cost of moving
            self._move_count += 1
        game_over = False  
        return next_state, reward, game_over

    def update(self, state, action, next_state, reward):
        """
        Update the value associated with a given state and action.
        Parameters:
            - state: a collection of coordinates representing the positions the snake occupies, and the current fruit position
            - action: a string representing the action to be executed 
            - next_state: the state after executing the action
            - reward: the reward associated with executing the action during the given state
        """
        q_val = self.get_Qvalue(state, action)
        self._q_table[(state, action)] = q_val + self.alpha*(reward + self.discount*self.compute_value(next_state) - q_val)

    def get_legal_actions(self, curr_pos) -> list[Directions]:
        """
        Determine the successors of a given state
        Parameters: curr_pos is a tuple of coordinates indicating the state
        Returns: a list of valid successors represented as tuples of coordinate, action pairs
        """
        successors = []
        body_coords = self._game_state.get_body_coords()
        body_no_tail = body_coords[:-1]
        max_coord = self._game_state.get_size()+1
        
        for action in Directions.DIRECTIONS:
            next_pos = tuple(Directions.update_position(curr_pos, action))
            # ignore moves that hit walls or are out of bounds. Also ignore if a move will run into a body part
            if max_coord <= next_pos[0] or next_pos[0] < 1 or max_coord <= next_pos[1] or next_pos[1] < 1:
                continue 
            if next_pos in body_no_tail or (len(body_coords) == 2 and next_pos == body_no_tail):
                continue
            successors.append(action)

        if successors == []:  # If there were no options that avoided collisions, do a random action
            action = random.choice(Directions.DIRECTIONS)
            return [action]
        return successors
    
    def train(self):
        """
        Train the agent over the number of training episodes specified in the constructor. An episode consists of a complete game
        of snake.
        """
        self.epsilon = self._epsilon_backup
        for i in range(self.num_training):
            if self.verbose and i % self.print_rate == 0:
                print(i, self.epsilon)
            # if i == 50000:
            #     self.save_weights("weights/ql/ql_9x9_50k_weights.pkl")
            # elif i == 75000:
            #     self.save_weights("weights/ql/ql_9x9_75k_weights.pkl")
            state = self.get_game_state()
            game_over = False
            while not game_over:
                action = self.get_action(state)
                next_state, reward, game_over = self.take_action(state, action)
                self.update(state, action, next_state, reward)
                state = next_state
            self.epsilon = max(0.1, self.epsilon*self.decay)
            self._game_state.reset_game()

    def curriculum_train(self, fruit_count=10):
        """
        Train the agent over a specific curriculum where the agent gets the chance to simulate playing at different lengths
        and has to eat fruit at each position on the grid a certain number of times
        """
        starting_states = {}
        starting_pos = None
        trials = 0
        size = self._game_state.get_size()
        self.epsilon = self._epsilon_backup
        food_counts = {} # tracking how many times the fruit has appeared at each coord for each snake size
        for i in range(1,size*size):
            food_counts[i] = {}
            for j in range(1, size+1):
                for k in range(1, size+1):
                    food_counts[i][(k,j)] = fruit_count

        for snake_len in range(1, size * size-size): # run for each snake size
            pos = self._last_fruit_coords
            while sum(food_counts[snake_len].values()) > 0: # ensure each position is visited fully
                state = self.get_game_state()
                game_over = False
                trials += 1
                
                while not game_over: # run a full game
                    action = self.get_action(state)
                    next_state, reward, game_over = self.take_action(state, action)

                    fruit_moved = self._last_fruit_coords != pos # last fruit changed in take_action
                    curr_food_counts = food_counts.get(self._game_state.get_snake_len(), [-1])
                    # move the fruit to a location less visited when eaten
                    if not game_over and fruit_moved and max(curr_food_counts.values()) > 0:
                        valid_pos = [key for key, value in curr_food_counts.items() 
                                     if value > 0 and key not in next_state[0]] # enforce that a fruit isn't placed where the body is.
                        if valid_pos != []:
                            pos = valid_pos.pop(random.randint(0, len(valid_pos)-1))
                            curr_food_counts[pos] -= 1
                            self._game_state.move_fruit(pos)
                            if self._game_state.get_snake_len() not in starting_states: # store starting states of when fruit was reached
                                starting_states[self._game_state.get_snake_len()] = set()
                            starting_states[self._game_state.get_snake_len()].add(tuple(next_state[0]))
                            next_state = (next_state[0], pos)
                            self._last_fruit_coords = pos
                    self.update(state, action, next_state, reward)
                    state = next_state

                self.epsilon = max(0.2, self.epsilon*self.decay)
                curr_food_counts = food_counts[snake_len].values()
                self._game_state.reset_game()
                if self._last_fruit_coords != pos and max(curr_food_counts) > 0: # set the next fruit on the board
                    valid_pos = [key for key, value in food_counts[snake_len].items() if value > 0]
                    pos = valid_pos.pop(random.randint(0, len(valid_pos)-1)) 
                    food_counts[snake_len][pos] -= 1
                    self._game_state.move_fruit(pos)
                    self._last_fruit_coords = pos
                elif self._last_fruit_coords == pos and max(curr_food_counts) > 0: # snake died and didn't eat fruit
                    self._game_state.move_fruit(pos)
                    self._last_fruit_coords = pos

                # place the snake somewhere compatible with the new fruit position
                if snake_len == 1 and self._game_state.get_body_coords()[0] == pos: 
                    if pos == (1,1): # this handles when there is a lack of recorded starting states
                        self._game_state.set_snake_pos(((1,2),))
                    else:
                        self._game_state.set_snake_pos(((1,1),))    
                elif snake_len > 1:
                    valid_pos = [state for state in starting_states[snake_len] if pos not in state]
                    if valid_pos == []: 
                        continue
                    starting_pos = random.choice(valid_pos)
                    self._game_state.set_snake_pos(starting_pos)   
            print(snake_len)
        self._game_state.reset_game()
        return trials
    
    def save_weights(self, filepath='weights/ql_weights.pkl'):
        """
        Serialize the learned Q values so they can be reloaded later
        """
        with open(filepath, 'wb') as file:
            pickle.dump(self._q_table, file) 

    def restore_weights(self, filepath='weights/ql_weights.pkl'):
        """
        Unserialize learned Q values to remember past training.
        """
        with open(filepath, 'rb') as file:
            self._q_table = pickle.load(file)


class ApproximateQAgent(QLearningAgent):
    """
    This class represents an agent that uses approximate Q-learning in order to determine which actions would best result
    in fulfilling its goals. It undergoes training episodes in order to learn, and then can be used to perform what
    it has learned.
    """
    def __init__(self, game_state, num_training=10000, epsilon=1, alpha=0.3, gamma=0.7, decay=0.9997, 
                 verbose=True, print_rate=100):
        """
        Initialize the approximate Q-learning agent. Inherits methods from the Q-Learning agent class 
        Parameters:
            - alpha : the learning rate
            - epsilon: the exploration rate
            - gamma: discount factor
            - num_training: number of training episodes
            - decay: epsilon decay rate
            - verbose: whether to print number of completed episodes during training
            - print_rate: the rate at which prints happen if verbose is True
        """
        super().__init__(game_state, num_training, epsilon, alpha, gamma, decay, verbose, print_rate)
        self._weights = {}

    def get_Qvalue(self, state, action):
        """
        Returns the approximate Q value for a given state and action. Default value of 0 is returned
        if the state has not been encountered before
        """
        features_vector = self.get_features(state, action)
        result = 0
        for feature in features_vector:
            weight = self._weights.get(feature, 0)
            result += features_vector[feature] * weight   
        return result

    def update(self, state, action, next_state, reward):
        """
        Update the feature weight associated with a given state and action.
        Parameters:
            - state: a collection of coordinates representing the positions the snake occupies, and the current fruit position
            - action: a string representing the action to be executed 
            - next_state: the state after executing the action
            - reward: the reward associated with executing the action during the given state
        """
        features_vector = self.get_features(state, action)
        difference = reward + self.discount*self.compute_value(next_state) - self.get_Qvalue(state, action)
        for feature in features_vector:
            weight = self._weights.get(feature, 0)
            self._weights[feature] = weight + self.alpha*difference*features_vector[feature]

    def get_features(self, state, action):
        """
        Defines the features used to approximate the Q-values for state action pairs. Commented out lines are experimental
        features.
        Parameters:
            - state : a collection of coordinates representing the positions the snake occupies, and the current fruit position
            - action: a string representing the action to be executed 
        Returns: A dictionary mapping the features to their values
        """
        body_coords = state[0]
        fruit_coords = state[1]
        walls = self._game_state.wall_coords
        size = self._game_state.get_size()
        features = {}
        next_x, next_y = Directions.update_position(body_coords[0], action)

        if fruit_coords:
            dist_to_food = manhattan_distance((next_x, next_y), fruit_coords) # distance to the fruit
            features['food_dist'] = dist_to_food / 2 
            # features["inv_food_dist"] = size / (1 + dist_to_food)

            features["food_dx_after_move"] = (fruit_coords[0] - next_x)
            features["food_dy_after_move"] = (fruit_coords[1] - next_y)

            # dx = fruit_coords[0] - next_x
            # dy = fruit_coords[1] - next_y

            # features["food_north"] = 1 if dy < 0 else 0
            # features["food_south"] = 1 if dy > 0 else 0
            # features["food_west"] = 1 if dx < 0 else 0
            # features["food_east"] = 1 if dx > 0 else 0

            # import math
            # angle = math.atan2(dy, dx)  # gives angle in radians
            # features["angle_to_food_bucket"] = int(angle / (math.pi / 4)) # 8 directions (0-7)

            curr_dist = manhattan_distance(body_coords[0], fruit_coords)
            features["moving_closer_to_food"] = 1 if dist_to_food < curr_dist else -1

            # features["moving_toward_food_x"] = np.sign(fruit_coords[0] - next_x) 
            # features["moving_toward_food_y"] = np.sign(fruit_coords[1] - next_y) 
            # features["food_distance_change"] = (manhattan_distance(body_coords[0], fruit_coords) - dist_to_food) / 2 
        else:
            features['won'] = 1

        # dist_to_tail = manhattan_distance((next_x, next_y), body_coords[-1]) if len(body_coords) > 1 else 0
        # features["distance_to_tail"] = dist_to_tail

        # features['next_pos_safety'] = -1 if (next_x, next_y) in body_coords[:-1] or (next_x, next_y) in walls else 1
        # if features['next_pos_safety'] == 1:
        #     for direc in Directions.DIRECTIONS:
        #         next_pos = tuple(Directions.update_position((next_x, next_y), direc))
        #         if next_pos == body_coords[0]:
        #             continue
        #         elif next_pos in body_coords[:-1] or next_pos in walls:
        #             features[f'{direc}-safety'] = -1
        #         else:
        #             features[f'{direc}-safety'] = 1

        for key in features: # normalize the values based on the size of the grid
            features[key] = features[key] / size 
        
        return features
    
    def save_weights(self, filepath='weights/aql_weights.pkl'):
        """
        Serialize the learned Q values so they can be reloaded later
        """
        with open(filepath, 'wb') as file:
            pickle.dump(self._weights, file) 

    def restore_weights(self, filepath='weights/aql_weights.pkl'):
        """
        Unserialize learned Q values to remember past training.
        """
        with open(filepath, 'rb') as file:
            self._weights = pickle.load(file)


class DQLAgent(QLearningAgent):
    """
    This class represents an agent that uses Deep Q-learning in order to determine which actions would best result
    in fulfilling its goals. It undergoes training episodes in order to learn, and then can be used to perform what
    it has learned.
    """
    def __init__(self, game_state, num_training=10000, epsilon=1, alpha=0.3, gamma=0.7, decay=0.9997, batch_size=32,
                 verbose=True, print_rate=100):
        """
        Initialize the Deep Q-learning agent. Inherits methods from the Q-Learning agent class 
        Parameters:
            - alpha : the learning rate
            - epsilon: the exploration rate
            - gamma: discount factor
            - num_training: number of training episodes
            - decay: epsilon decay rate
            - batch_size: batch size for CNN updates
            - verbose: whether to print number of completed episodes during training
            - print_rate: the rate at which prints happen if verbose is True
        """
        super().__init__(game_state, num_training, epsilon, alpha, gamma, decay, verbose, print_rate)
        size = self._game_state.get_size()
        self._model = keras.Sequential([
                keras.Input(shape=(size+2, size+2, 4)),
                keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
                keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
                keras.layers.Flatten(),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.Dense(4)   # one Q per action
            ])

        self._model.compile(
                optimizer=keras.optimizers.Adam(1e-3),
                loss="mse"
            )
        
        # a model that updates less frequently to stabilize learning
        self._target_model = keras.models.clone_model(self._model)
        self._target_model.set_weights(self._model.get_weights())
        self._replay_buffer = deque(maxlen=10000)
        self.batch_size = batch_size
        self.target_update_freq = 16
        self.step_count = 0
        self.action_to_index = {
            'w': 0,  # up
            's': 1,  # down
            'a': 2,  # left
            'd': 3   # right
        }
        self.index_to_action = {v: k for k, v in self.action_to_index.items()}

    def compute_best_action(self, state):
        """
        Compute the best action that can be done at a given state. The best action corresponds to the 
        best Q value estimated by the CNN.
        Parameter: state is a collection of coordinates representing the positions the snake occupies, 
        and the current fruit position
        Returns: a string of the best action to take at the position
        """
        features = self.get_features(state)
        features = np.expand_dims(features, axis=0)
        q_values = self._model(features, training=False).numpy()[0]
        action_idx = np.argmax(q_values)
        action = self.index_to_action[action_idx]
        return action

    def update(self, state, action, next_state, reward):
        """
        Update the value associated with a given state and action. Updates to the CNN are done in batches,
        and a replay buffer is used to sample from previous states again.
        Parameters:
            - state: a collection of coordinates representing the positions the snake occupies, and the 
                    current fruit position
            - action: a string representing the action to be executed 
            - next_state: the state after executing the action
            - reward: the reward associated with executing the action during the given state
        """
        done = np.abs(reward) == 200
        action_idx = self.action_to_index[action]
        self._replay_buffer.append((state, action_idx, reward, next_state, done))
        
        if len(self._replay_buffer) < self.batch_size:
            return

        batch = random.sample(self._replay_buffer, self.batch_size)

        states, actions, rewards, next_states, done= zip(*batch)

        states = np.stack([self.get_features(s) for s in states])
        next_states = np.stack([self.get_features(s) for s in next_states])

        q_pred = self._model(states)
        q_next_online = self._model(next_states)
        q_next_target = self._target_model(next_states).numpy()

        best_actions = np.argmax(q_next_online, axis=1)

        q_target = q_pred.numpy().copy()

        for i in range(self.batch_size):
            if done[i]:
                q_target[i, actions[i]] = rewards[i]
            else:
                q_target[i, actions[i]] = (
                    rewards[i] + self.discount * q_next_target[i, best_actions[i]]
                )

        self._model.train_on_batch(states, q_target)

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self._target_model.set_weights(self._model.get_weights())

    def get_features(self, state):
        """
        Converts a given state into a binary grid representation where a 1 indicates
        the presence of a snake head, body, tail, or the position of the fruit.
        Parameter:
            - state: a tuple of the current snake and fruit positions.
        Returns: A binary feature grid.
        """
        body_coords = state[0]
        head = body_coords[0]
        tail = body_coords[-1]
        fruit_coords = state[1]
        size = self._game_state.get_size()
        # 0=head, 1=body, 2=fruit, 3=tail
        grid_repr = np.zeros((4, size+2, size+2), dtype=np.float32)
        grid_repr[0, head[1], head[0]] = 1
        for x,y in body_coords[1:-1]:
            grid_repr[1, y, x] = 1
        if fruit_coords != None:
            grid_repr[2, fruit_coords[1], fruit_coords[0]] = 1
        grid_repr[3, tail[1], tail[0]] = 1
        
        return np.transpose(grid_repr, (1, 2, 0))  # channels-last
    
    def save_weights(self, filepath='weights/deepql_weights.pkl'):
        """
        Serialize the learned model weights so they can be reloaded later
        """
        with open(filepath, 'wb') as file:
            pickle.dump(self._model.get_weights(), file) 

    def restore_weights(self, filepath='weights/deepql_weights.pkl'):
        """
        Unserialize learned model weights to remember past training.
        """
        with open(filepath, 'rb') as file:
            self._model.set_weights(pickle.load(file))
    

class DQL_AStar_Agent(DQLAgent):
    """
    This class represents an agent that uses Deep Q-learning and A* in order to determine which actions 
    would best result in fulfilling its goals. It undergoes training episodes in order to learn, and then
    can be used to perform what it has learned. A* helps inform the agent early on what paths are good to 
    explore.
    """
    def __init__(self, game_state, num_training=10000, epsilon=1, alpha=0.3, gamma=0.7, decay=0.9997, batch_size=32,
                 verbose=True, print_rate=100):
        """
        Initialize the hybrid learning agent. Inherits methods from the Deep Q-Learning agent class 
        Parameters:
            - alpha : the learning rate
            - epsilon: the exploration rate
            - gamma: discount factor
            - num_training: number of training episodes
            - decay: epsilon decay rate
            - batch_size: batch size for CNN updates
            - verbose: whether to print number of completed episodes during training
            - print_rate: the rate at which prints happen if verbose is True
        """
        super().__init__(game_state, num_training, epsilon, alpha, gamma, decay, batch_size, verbose, print_rate)
        self._aStar = AStarSearchAgent(game_state)
        self.training = True

    def compute_best_action(self, state):
        """
        Compute the best action that can be done at a given state. The best action corresponds to the 
        best Q value estimated by the CNN. When training, A* is used to inform the agent of good
        directions. 
        Parameter: state is a collection of coordinates representing the positions the snake occupies, 
        and the current fruit position
        Returns: a string of the best action to take at the position
        """
        features = self.get_features(state)
        features = np.expand_dims(features, axis=0)
        q_values = self._model(features, training=False).numpy()[0]

        if self.training: # when training, use A* to inform the agent of good directions
            mask = np.zeros(4, dtype=np.float32)

            self._aStar.update_fruit_coords()
            path = self._aStar.aStar_search()
            if path is not None and len(path) > 0:
                a = path[0]
                mask[self.action_to_index[a]] = 1

            # Local safety fallback
            for a in self.get_legal_actions(state[0][0]):
                mask[self.action_to_index[a]] = 1

            # If mask is empty, allow everything
            if mask.sum() == 0:
                mask[:] = 1

            # Apply mask
            q_values[mask == 0] = -1e9
        action_idx = np.argmax(q_values)
        action = self.index_to_action[action_idx]
        return action