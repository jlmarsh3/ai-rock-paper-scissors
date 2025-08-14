from dataclasses import dataclass
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple, List
import random

MOVES = ["R", "P", "S"]
NAME = {"R": "Rock", "P": "Paper", "S": "Scissors"}
BEATS = {"R": "S", "P": "R", "S": "P"}

@dataclass
class BeliefModel:
    n: int = 2
    alpha: float = 1.0

    def __post_init__(self):
        self.global_counts: Dict[str, int] = defaultdict(int)
        self.context_counts: Dict[Tuple[str, ...], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.player_history: Deque[str] = deque(maxlen=self.n)
        self.outcomes: Deque[str] = deque(maxlen=50)

    def update(self, player_move: str):
        self.global_counts[player_move] += 1
        ctx = tuple(self.player_history)
        self.context_counts[ctx][player_move] += 1
        self.player_history.append(player_move)

    def predict_distribution(self) -> Dict[str, float]:
        ctx = tuple(self.player_history)
        ctx_counts = self.context_counts[ctx]
        glob = self.global_counts
        total_glob = sum(glob.values())
        total_ctx = sum(ctx_counts.values())
        K = len(MOVES)
        p_glob = {m: (glob[m] + self.alpha) / (total_glob + K * self.alpha) if total_glob + K * self.alpha > 0 else 1.0 / K for m in MOVES}
        p_ctx = {m: (ctx_counts[m] + self.alpha) / (total_ctx + K * self.alpha) if total_ctx + K * self.alpha > 0 else 1.0 / K for m in MOVES}
        w_ctx = 1.0 - (1.0 / (1.0 + total_ctx / 5.0))
        w_ctx = max(0.2, min(0.85, w_ctx))
        p = {m: w_ctx * p_ctx[m] + (1 - w_ctx) * p_glob[m] for m in MOVES}
        s = sum(p.values())
        return {m: p[m] / s for m in MOVES}

class Exp3:
    def __init__(self, n_arms: int, gamma: float = 0.1):
        self.n = n_arms
        self.gamma = gamma
        self.weights = [1.0] * n_arms
        self.last_arm = None

    def probs(self) -> List[float]:
        total = sum(self.weights)
        return [(1 - self.gamma) * (w / total) + self.gamma / self.n for w in self.weights]

    def select(self) -> int:
        ps = self.probs()
        r = random.random()
        cum = 0.0
        for i, p in enumerate(ps):
            cum += p
            if r <= cum:
                self.last_arm = i
                return i
        self.last_arm = self.n - 1
        return self.n - 1

    def update(self, reward: float):
        if self.last_arm is None:
            return
        ps = self.probs()
        p = ps[self.last_arm]
        x = reward / max(p, 1e-9)
        self.weights[self.last_arm] *= (2.718281828 ** (self.gamma * x / self.n))
