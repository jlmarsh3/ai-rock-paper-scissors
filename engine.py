from models import BeliefModel, Exp3, MOVES
from utils import counter_move
from typing import List, Tuple, Dict

class AdaptiveRPS:
    def __init__(self):
        self.model = BeliefModel(n=2, alpha=0.8)
        self.bandit = Exp3(n_arms=3, gamma=0.12)
        self.history: List[Tuple[str, str, str, str]] = []
        self.comp_last_move = None
        self.player_last_move = None

    def _strategy_predict_context(self):
        p = self.model.predict_distribution()
        pred_player = max(p.items(), key=lambda kv: kv[1])[0]
        comp = counter_move(pred_player)
        return comp, p, "ContextCounter"

    def _strategy_react_to_last(self):
        p = {m: 1/3 for m in MOVES}
        if self.player_last_move is not None and len(self.history) > 0:
            last_outcome = self.history[-1][2]
            if last_outcome == "win":
                p = {m: 0.8 if m == self.player_last_move else 0.1 for m in MOVES}
            elif last_outcome == "loss":
                if self.comp_last_move is not None:
                    likely = counter_move(self.comp_last_move)
                    p = {m: 0.7 if m == likely else 0.15 for m in MOVES}
            else:
                for m in MOVES:
                    p[m] = 0.2
                for m in MOVES:
                    if m != self.player_last_move:
                        p[m] += 0.3 / 2
        pred_player = max(p.items(), key=lambda kv: kv[1])[0]
        comp = counter_move(pred_player)
        return comp, p, "LastRoundHeuristic"

    def _strategy_global_freq(self):
        counts = self.model.global_counts
        total = sum(counts.values())
        if total == 0:
            p = {m: 1/3 for m in MOVES}
        else:
            p = {m: (counts[m] + 0.8) / (total + 3*0.8) for m in MOVES}
        pred_player = max(p.items(), key=lambda kv: kv[1])[0]
        comp = counter_move(pred_player)
        return comp, p, "GlobalFreqCounter"

    def choose_move(self):
        arm = self.bandit.select()
        if arm == 0:
            comp, p, name = self._strategy_predict_context()
        elif arm == 1:
            comp, p, name = self._strategy_react_to_last()
        else:
            comp, p, name = self._strategy_global_freq()
        return comp, p, name, arm

    def play_round(self, player_move: str) -> Dict:
        comp, p_dist, strat_name, arm = self.choose_move()
        from utils import result
        r = result(player_move, comp)
        bot_reward = {"loss": 1.0, "tie": 0.5, "win": 0.0}[r]
        self.bandit.update(bot_reward)
        self.model.update(player_move)
        self.model.outcomes.append(r)
        self.history.append((player_move, comp, r, strat_name))
        self.comp_last_move = comp
        self.player_last_move = player_move
        return {
            "player": player_move,
            "computer": comp,
            "outcome": r,
            "strategy": strat_name,
            "predicted_player_dist": p_dist,
            "bandit_weights": list(self.bandit.weights),
        }

    def score(self) -> Tuple[int, int, int]:
        w = sum(1 for _, _, o, _ in self.history if o == "win")
        l = sum(1 for _, _, o, _ in self.history if o == "loss")
        t = sum(1 for _, _, o, _ in self.history if o == "tie")
        return w, l, t
