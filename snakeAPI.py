"""
Docstring for backend.snakeAPI

"""
from snake import Grid
from snakeAgents import AStarSearchAgent, QLearningAgent, \
                        ApproximateQAgent, DQLAgent
import random
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ai-snake-agents-frontend.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Ping(BaseModel):
    ping: str

class Pong(BaseModel):
    pong: str

class SimulationRequest(BaseModel):
    agent: str
    eps: str
    grid_size: int
    seed: str

class State(BaseModel):
    snake: list[int]
    fruit: int
    won: bool
    died: bool

class SimulationResponse(BaseModel):
    states: list[State]


@app.post("/ping", response_model=Pong)
def ping(req: Ping):
    return {"pong": "pong"}

@app.post("/simulate", response_model=SimulationResponse)
def run_simulation(req: SimulationRequest):
    states = []
    if req.seed != "":
        random.seed(req.seed)
    grid = Grid(req.grid_size)

    # e.x. weights/deep-ql/deep-ql_3x3_1k_weights.pkl
    weights = f"weights/{req.agent}/{req.agent}_{req.grid_size}x{req.grid_size}_{req.eps}_weights.pkl"

    match req.agent:
        case "a*":
            states = aStar_game(grid)
        case "ql":
            states = Qlearning_games(grid, QLearningAgent(grid), weights)
        case "apx-ql":
            states = Qlearning_games(grid, ApproximateQAgent(grid), weights)
        case "deep-ql":
            states = Qlearning_games(grid, DQLAgent(grid), weights)

    return {"states": states}



def aStar_game(grid: Grid):
    """
    Run the game using a AStarSearchAgent who chooses moves based on paths created using the
    A* search algorithm
    Parameters: grid is an object of the Grid class
    """
    aStar_agent = AStarSearchAgent(grid)
    size = grid.get_size() + 2
    valid = True
    fruit_x, fruit_y = grid.get_fruit_coords()
    state = {
        "snake" : [y*size + x for x,y in grid.get_body_coords()],
        "fruit" : fruit_y * size + fruit_x,
        "won" : aStar_agent.is_goal_state(),
        "died" : not valid
    }
    states = [state]

    while not aStar_agent.is_goal_state():
        moves = aStar_agent.aStar_search()
        for move in moves:
            valid = grid.move_snake(move)
            if grid.get_fruit_coords():
                fruit_x, fruit_y = grid.get_fruit_coords()
            else:
                fruit_x, fruit_y = -1,0
            state = {
                "snake" : [y*size + x for x,y in grid.get_body_coords()],
                "fruit" : fruit_y * size + fruit_x,
                "won" : aStar_agent.is_goal_state(),
                "died" : not valid
            }
            states.append(state)

            if aStar_agent.is_goal_state(): 
                break
            elif not valid:
                break
        if not valid or aStar_agent.is_goal_state():
            break
        aStar_agent.update_fruit_coords()
    
    return states


def Qlearning_games(grid: Grid, agent: QLearningAgent, weights: str):
    agent.restore_weights(weights)
    size = grid.get_size() + 2
    fruit_x, fruit_y = grid.get_fruit_coords()
    state_log = {
        "snake" : [y*size + x for x,y in grid.get_body_coords()],
        "fruit" : fruit_y * size + fruit_x,
        "won" : agent.is_goal_state(),
        "died" : False
    }
    state_logs = [state_log]

    game_over = False
    state = agent.get_game_state()
    while not game_over:
        action = agent.compute_best_action(state)
        next_state, reward, game_over = agent.take_action(state, action)

        if grid.get_fruit_coords():
            fruit_x, fruit_y = grid.get_fruit_coords()
        else:
            fruit_x, fruit_y = -1,0
        state_log = {
                "snake" : [y*size + x for x,y in grid.get_body_coords()],
                "fruit" : fruit_y * size + fruit_x,
                "won" : agent.is_goal_state(),
                "died" : reward == -200 # collision amount
            }
        state_logs.append(state_log)

        state = next_state
    
    return state_logs



# uvicorn snakeAPI:app --reload