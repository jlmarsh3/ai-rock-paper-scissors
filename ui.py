import streamlit as st
from engine import AdaptiveRPS
from models import NAME, MOVES

st.set_page_config(page_title="AI Rock-Paper-Scissors", page_icon="✊✋✌️")
st.title("✊✋✌️ AI Rock‑Paper‑Scissors")
st.caption("Adaptive opponent with online learning + adversarial bandit strategy selection")

if "engine" not in st.session_state:
    st.session_state.engine = AdaptiveRPS()

eng = st.session_state.engine

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🪨 Rock", use_container_width=True):
        st.session_state.last_result = eng.play_round("R")
with col2:
    if st.button("📄 Paper", use_container_width=True):
        st.session_state.last_result = eng.play_round("P")
with col3:
    if st.button("✂️ Scissors", use_container_width=True):
        st.session_state.last_result = eng.play_round("S")

st.divider()

if "last_result" in st.session_state:
    w, l, t = eng.score()
    st.metric(label="Score (You / Bot)", value=f"{w} / {l}", delta=f"Ties {t}")
    lr = st.session_state.last_result
    st.markdown(
        f"""
        <div style='border:1px solid #ddd; border-radius:10px; padding:1.2em; background-color:#fafbfc; margin-bottom:1em;'>
            <h4 style='margin-top:0;'>Last Round</h4>
            <p><b>You:</b> {NAME[lr['player']]} &nbsp;|&nbsp; <b>Computer:</b> {NAME[lr['computer']]}</p>
            <p><b>Result:</b> {'✅ You win' if lr['outcome']=='win' else ('🤖 Computer wins' if lr['outcome']=='loss' else '🤝 Tie')}</p>
            <p><b>Bot Strategy:</b> <span style='color:#555;'>{lr['strategy']}</span></p>
            <p><b>Predicted Your Move:</b> <span style='color:#555;'>{', '.join([f'{NAME[m]}: {round(lr['predicted_player_dist'][m],3)}' for m in MOVES])}</span></p>
        </div>
        """,
        unsafe_allow_html=True
    )

with st.expander("Your Tendencies (learned so far)"):
    gc = eng.model.global_counts
    total = sum(gc.values())
    if total == 0:
        st.info("Play a few rounds to see your profile.")
    else:
        dist = {NAME[m]: round((gc[m] + 0.8) / (total + 3 * 0.8), 3) for m in MOVES}
        st.write("Global move distribution (Dirichlet-smoothed):")
        st.write(dist)

with st.expander("Strategy Weights (EXP3)"):
    st.write({"ContextCounter": eng.bandit.weights[0], "LastRoundHeuristic": eng.bandit.weights[1], "GlobalFreqCounter": eng.bandit.weights[2]})

with st.sidebar:
    st.header("Controls")
    if st.button("Reset Game"):
        st.session_state.engine = AdaptiveRPS()
        st.session_state.pop("last_result", None)
        st.experimental_rerun()
    st.markdown("""
    **How it learns**
    - Updates a Bayesian frequency model after every click.
    - Picks among 3 strategies with an adversarial bandit (EXP3), rewarding winning strategies.
    - Explores continuously, so it can recover if you change patterns.
    """)

st.markdown("---")
