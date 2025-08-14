
# 🤖 AI Rock-Paper-Scissors — Adaptive Opponent

Welcome to the AI Rock-Paper-Scissors sandbox! This project showcases online learning, adversarial bandit strategy selection, and a modern Streamlit UI. Play against an adaptive computer opponent that learns your patterns and explains its moves.

---

## 🚀 Features

- **Online Learning:** The bot updates its beliefs after every round—no retrain button needed.
- **Context Modeling:** Uses a Dirichlet-smoothed n-gram frequency model (n=2 by default) to predict your next move, with global fallback.
- **Adversarial Bandit (EXP3):** Selects among multiple counter-strategies, adapting when you change behavior.
- **Strategy Explanations:** See why the bot picked its move, including predicted player distribution and chosen strategy.
- **Modern UI:** Built with Streamlit, featuring persistent session state and a clean, responsive layout.
- **No Server/DB Required:** All learning is in-memory and session-based.
- **Easy Reset:** Instantly reset the game and bot learning from the sidebar.

---

## 🖥️ Demo

![Demo Screenshot](demo_screenshot.png)

---

## 📦 File Structure

```
.
├── models.py        # BeliefModel, EXP3, constants
├── engine.py        # AdaptiveRPS game logic
├── utils.py         # Utility functions
├── ui.py            # Streamlit UI and layout
├── requirements.txt # Python dependencies
├── virtualenv.sh    # Quick virtualenv setup
├── README.md        # This file
└── LICENSE          # GPLv3 License
```

---

## 🏁 Getting Started

1. **Clone the repo:**
    ```bash
    git clone https://github.com/jlmarsh3/ai-rock-paper-scissors.git
    cd ai-rock-paper-scissors
    ```
2. **Set up your environment:**
    ```bash
    source virtualenv.sh
    ```
3. **Run the app:**
    ```bash
    streamlit run ui.py
    ```

---

## 🧠 How It Works

- **Learning:** After each round, the bot updates a Bayesian frequency model of your moves, conditioned on recent history.
- **Strategy Selection:** The bot uses EXP3 (adversarial bandit) to pick among three strategies:
  - ContextCounter: Predicts your next move from recent history.
  - LastRoundHeuristic: Reacts to your last move and outcome.
  - GlobalFreqCounter: Counters your most frequent move overall.
- **Explanations:** The UI shows the bot's predicted distribution for your next move and the strategy it used.

---

## 🎨 UI Highlights

- **Scoreboard:** See your wins, losses, and ties at a glance.
- **Last Round Card:** Detailed breakdown of the previous round, including moves, outcome, strategy, and prediction.
- **Tendencies:** View your learned global move distribution.
- **Strategy Weights:** See how the bot is weighting its strategies in real time.
- **Sidebar Controls:** Reset the game and read about the learning process.

---

## 📚 License

This project is licensed under the GNU GPLv3. See `LICENSE` for details.

---

