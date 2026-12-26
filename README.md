# The Curious CartPole — Deep Q-Learning on CartPole-v1

**Project page:** https://shehab1-coding.github.io/cartpole-dqn/ (result and how to run it locally)

Course project for **Computational Cognitive Science, Fall 2026** (Prof. Alaa E. Abdel-Hakim).
A DQN agent that learns to balance the CartPole, built in the five stages of the brief,
with real training runs, held-out evaluation, figures and a report.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_all.py --quick     # ~2 min smoke run, writes results/
python scripts/run_all.py             # full run (~5 min on one CPU core)
```

Every figure, model and number in the report is produced by `scripts/run_all.py`
into `results/`.

## Layout

```
src/
  config.py         all hyper-parameters in one dataclass
  env_utils.py      Stage 1: environment, MDP description, random baseline
  replay_buffer.py  Stage 2: circular NumPy experience-replay buffer
  network.py        Stage 2: DQN (4-128-128-2) + DeepDQN + WideDQN
  agent.py          Stage 2-3: Bellman update, training loop, validation, save/load
  plotting.py       Stage 4: learning curves, policy grid, sweep heatmap
  experiments.py    Stage 5: hyper-parameter sweep, architecture and buffer studies
scripts/
  run_all.py        runs every stage and writes results/
  make_gif.py       renders a greedy rollout to results/cartpole_trained_agent.gif
notebooks/
  CartPole_DQN_Stages1_5.ipynb   the same pipeline, cell by cell, with explanations
report/REPORT.md    the written report
results/            JSON result summaries (figures and models are generated locally)
```

## What the agent is

* **State**: 4 reals (cart position, cart velocity, pole angle, pole angular velocity).
* **Action**: 2 (push left / right).
* **Reward**: +1 per step; the episode ends at 500 steps or when the pole falls.
* **Learning**: Q-learning with a neural network, experience replay, a frozen target
  network updated every 10 episodes, epsilon-greedy exploration, MSE/Huber TD loss.
* **Evaluation**: greedy policy on a *separate* environment with seeds never used for
  training or model selection; the final number is a 100-episode mean.

The notebook can be re-run top to bottom in about a minute. The `results/`
folder holds the JSON summaries; figures and trained models are regenerated
locally by `scripts/run_all.py` and are not stored in this repository.

## Results (produced by this repository)

| Run | Episodes | Best validation | Test mean (100 episodes) | Solved rate |
|---|---|---|---|---|
| Random policy | — | — | 26.0 | 0% |
| Brief defaults | 500 | 500.0 (ep 450) | **500.0** | 100% |
| Tuned (five settings changed) | 500 | 374.6 (ep 75) | 288.7 | 0% |

The two learned runs differ in **five settings at once** (seed, epsilon decay, loss, gradient
clip, buffer size), so their 200-point gap says nothing about which setting caused it.

Variance measured with the configuration held fixed (`scripts/seed_study.py`):

| Seed | Test mean (100 ep.) | Solved rate |
|---|---|---|
| 0 | 500.0 | 100% |
| 3 | 487.6 | 92% |
| 7 | 347.0 | 10% |

One setting changed, 153 points of spread. See `report/REPORT.md` §4.3 for the analysis.

## Reproducing one experiment

```python
from src.config import Config
from src.agent import train_dqn
res = train_dqn(Config(episodes=500, seed=0), verbose=True)
print(res["final_eval_mean"])
```

## Tests

```bash
python -m pytest tests/ -q      # or: python tests/test_smoke.py
```
