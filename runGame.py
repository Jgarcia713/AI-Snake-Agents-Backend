"""
File: runGame.py
Author: Jakob Garcia
The controller to run the program. A sample of the output looks like the image below, 
where S represents the head of the snake, T represents the tail, O represents the body, 
[a] represents a fruit, [ ] represents an empty spot, and === represents a wall. 
There is output at the bottom as well for the coordinates of each body part in the order 
they are connected to the snake.
=====================
=== O  O  O  T [ ]===
=== O [ ][ ][ ][ ]===
=== O  O  O [a][ ]===
===[ ][ ] O [ ][ ]===
===[ ][ ] O  S [ ]===
=====================
S(4, 5)O(3, 5)O(3, 4)O(3, 3)O(2, 3)O(1, 3)O(1, 2)O(1, 1)O(2, 1)O(3, 1)T(4, 1)
"""
import os
from snake import Grid, Directions
from snakeAgents import RandomAgent, AStarSearchAgent, QLearningAgent, \
                        ApproximateQAgent, DQLAgent, DQL_AStar_Agent
import time
import argparse

def random_game(grid: Grid):
    """
    Run the game using a RandomAgent who randomly chooses moves
    Parameters: grid is an object of the Grid class
    """
    random_agent = RandomAgent(grid)
    valid = True

    while not random_agent.is_goal_state():
        os.system('cls')
        move = random_agent.get_successors()
        valid = grid.move_snake(move)

        print(grid)
        print(grid._snake)
        if not valid:
            break
        elif random_agent.is_goal_state(): 
            print("You Win!")
        time.sleep(DELAY)
    

def aStar_game(grid: Grid):
    """
    Run the game using a AStarSearchAgent who chooses moves based on paths created using the
    A* search algorithm
    Parameters: grid is an object of the Grid class
    """
    aStar_agent = AStarSearchAgent(grid)
    valid = True
    print(grid)

    move_count = 0
    while not aStar_agent.is_goal_state():
        moves = aStar_agent.aStar_search()
        for move in moves:
            os.system('cls')
            valid = grid.move_snake(move)
            move_count += 1
            print(grid)
            print(grid._snake)
            if aStar_agent.is_goal_state(): 
                break
            elif not valid:
                break
            time.sleep(DELAY)
        if not valid or aStar_agent.is_goal_state():
            break
        aStar_agent.update_fruit_coords()


def Qlearning_game(grid: Grid):
    os.system('cls')
    qLearning_agent = QLearningAgent(grid, gamma=0.7, alpha=0.3, num_training=100000, epsilon=1, decay=0.9999, print_rate=1000)
    trials = qLearning_agent.curriculum_train(50)
    qLearning_agent.train()
    # qLearning_agent.save_weights("weights/ql/ql_7x7_100k_weights.pkl")

    # qLearning_agent.restore_weights("weights/ql/ql_7x7_100k_weights.pkl")

    print(grid)
    input("Press enter to start")
    game_over = False
    move_count = 0
    state = qLearning_agent.get_game_state()
    while not game_over:
        os.system('cls')
        move_count += 1
        action = qLearning_agent.compute_best_action(state)
        next_state, _, game_over = qLearning_agent.take_action(state, action)
        state = next_state

        print(grid)
        print(grid._snake)
        time.sleep(DELAY)


def approx_Qlearning_game(grid: Grid):
    os.system('cls')
    approx_learning_agent = ApproximateQAgent(grid, gamma=0.7, alpha=0.4, num_training=100000, epsilon=1, print_rate=1000)
    trials = approx_learning_agent.curriculum_train(50)
    approx_learning_agent.train()
    # approx_learning_agent.save_weights("weights/apx-ql/apx-ql_9x9_100k_weights.pkl")
    # approx_learning_agent.restore_weights("weights/apx-ql/apx-ql_5x5_100k_weights.pkl")

    print(grid)
    input("Press enter to start")
    game_over = False
    move_count = 0
    state = approx_learning_agent.get_game_state()
    while not game_over:
        os.system('cls')
        move_count += 1
        action = approx_learning_agent.compute_best_action(state)
        next_state, _, game_over = approx_learning_agent.take_action(state, action)
        state = next_state

        print(grid)
        print(grid._snake)
        time.sleep(DELAY)


def deep_Qlearning_game(grid: Grid):
    os.system('cls')
    dql_agent = DQLAgent(grid, gamma=0.7, alpha=0.4, num_training=1000, epsilon=0.8, decay=0.99, batch_size=64, print_rate=10)
    trials = dql_agent.curriculum_train(5)
    dql_agent.train()
    # dql_agent.save_weights("weights/deep-ql/deep-ql_3x3_1k_weights.pkl")
    # dql_agent.restore_weights("weights/deep-ql/deep-ql_5x5_5k_weights.pkl")

    print(grid)
    input("Press enter to start")
    game_over = False
    move_count = 0
    state = dql_agent.get_game_state()
    while not game_over:
        os.system('cls')
        move_count += 1
        action = dql_agent.compute_best_action(state)
        next_state, _, game_over = dql_agent.take_action(state, action)
        state = next_state

        print(grid)
        print(grid._snake)
        time.sleep(DELAY)


def deepQ_AStar_game(grid: Grid):
    os.system('cls')
    dql_agent = DQL_AStar_Agent(grid, gamma=0.7, alpha=0.4, num_training=100, epsilon=0.8, batch_size=64)
    # trials = dql_agent.curriculum_train(10)
    dql_agent.train()
    dql_agent.training = False # turn of A* masking

    print(grid)
    input("Press enter to start")
    game_over = False
    move_count = 0
    state = dql_agent.get_game_state()
    while not game_over:
        os.system('cls')
        move_count += 1
        action = dql_agent.compute_best_action(state)
        print(action)
        next_state, _, game_over = dql_agent.take_action(state, action)
        state = next_state

        print(grid)
        print(grid._snake)
        time.sleep(DELAY)


def debug_play(grid: Grid):
    """
    Run the game without an agent, and instead take keyboard input to test the behavior of the game
    Parameters: grid is an object of the Grid class
    """
    move = input()
    valid = True
    while move != 'end':
        os.system('cls')
        if move.lower() in Directions.DIRECTIONS and move != '':
            valid = grid.move_snake(move.lower())

        print(grid)
        print(grid._snake)
        if valid:
            move = input()
        elif grid.has_won(): 
            print("You Win!")
            break
        else:
            break


def main(args):
    os.system('cls')
    global GRID_SIZE, DELAY
    GRID_SIZE = args.grid_size
    DELAY = args.delay

    grid = Grid(GRID_SIZE)

    match args.game:
        case 'debug':
           debug_play(grid)
        case 'rand':
            random_game(grid)
        case "a*":
            aStar_game(grid)
        case "ql":
            Qlearning_game(grid)
        case "apx-ql":
            approx_Qlearning_game(grid)
        case "deep-ql":
            deep_Qlearning_game(grid)
        case "deep-a*":
            deepQ_AStar_game(grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Snake Game Runner")
    parser.add_argument(
        "--game",
        choices=[
            "debug",
            "rand",
            "a*",
            "ql",
            "apx-ql",
            "deep-ql",
            "deep-a*",
        ],
        default="a*",
        help="Which game mode to run",
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=5,
        help="Grid size (must be >= 3)",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Delay between steps (seconds)",
    )

    args = parser.parse_args()

    if args.grid_size < 3:
        parser.error("grid-size must be >= 3")

    if args.delay < 0:
        parser.error("delay must be >= 0")

    main(args)