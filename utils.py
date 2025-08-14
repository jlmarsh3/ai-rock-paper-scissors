import random
from typing import Dict
from models import MOVES, BEATS

def result(player: str, comp: str) -> str:
    if player == comp:
        return "tie"
    return "win" if BEATS[player] == comp else "loss"

def counter_move(predicted_player_move: str) -> str:
    for m, b in BEATS.items():
        if b == predicted_player_move:
            return m
    return random.choice(MOVES)

def soft_argmax_move(probs: Dict[str, float], temperature: float = 0.0) -> str:
    if temperature <= 1e-9:
        return max(probs.items(), key=lambda kv: kv[1])[0]
    r = random.random()
    cum = 0.0
    for m in MOVES:
        cum += probs[m]
        if r <= cum:
            return m
    return MOVES[-1]
