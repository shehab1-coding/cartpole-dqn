"""Central configuration for the CartPole DQN project.

Every hyper-parameter used anywhere in the project lives here so that an
experiment can be described by one object (and reproduced from one dict).
"""
from dataclasses import dataclass, asdict, replace


@dataclass
class Config:
    # --- environment -------------------------------------------------------
    env_id: str = "CartPole-v1"
    max_steps: int = 500          # CartPole-v1 truncates at 500 steps

    # --- training budget ---------------------------------------------------
    episodes: int = 500

    # --- network -----------------------------------------------------------
    hidden_dim: int = 128
    lr: float = 1e-3

    # --- reinforcement learning -------------------------------------------
    buffer_capacity: int = 10_000
    batch_size: int = 64
    gamma: float = 0.99
    target_update_freq: int = 10   # in episodes, as in the project brief
    double_dqn: bool = False       # improvement studied in Stage 5
    loss: str = "mse"              # "mse" (as in the brief) or "huber"

    # --- exploration -------------------------------------------------------
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_tau: float = 200.0     # eps = end + (start-end)*exp(-episode/tau)

    # --- evaluation --------------------------------------------------------
    eval_every: int = 20           # validate every N training episodes
    eval_episodes: int = 5         # episodes per validation round
    test_episodes: int = 100       # final held-out test episodes
    solved_reward: float = 475.0   # CartPole-v1 "solved" convention

    # --- reproducibility ---------------------------------------------------
    seed: int = 0
    grad_clip: float = 1.0
    train_every: int = 1           # gradient step per environment step
    # The brief stores (terminated or truncated) as "done". CartPole truncates at
    # 500 steps, so that marks a *time limit* as a terminal state and biases every
    # Q-value near the horizon. False = bootstrap through truncation (correct).
    truncation_as_terminal: bool = True

    def to_dict(self):
        return asdict(self)

    def with_(self, **kwargs):
        """Return a copy with some fields replaced (used by the sweeps)."""
        return replace(self, **kwargs)
