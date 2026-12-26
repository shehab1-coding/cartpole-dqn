"""Stage 1: environment setup, MDP description and the random baseline."""
import numpy as np
import gymnasium as gym


def make_env(env_id="CartPole-v1", seed=None, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def describe_env(env):
    """Everything Task 1.1 asks us to print, plus the physical meaning."""
    low = env.observation_space.low
    high = env.observation_space.high
    names = ["cart position", "cart velocity", "pole angle", "pole angular velocity"]
    units = ["m", "m/s", "rad", "rad/s"]
    state_vars = [
        {"name": n, "unit": u, "low": float(l), "high": float(h)}
        for n, u, l, h in zip(names, units, low, high)
    ]
    return {
        "env_id": env.spec.id,
        "observation_shape": tuple(env.observation_space.shape),
        "observation_dtype": str(env.observation_space.dtype),
        "action_space_n": int(env.action_space.n),
        "action_meanings": {0: "push cart left", 1: "push cart right"},
        "max_episode_steps": int(env.spec.max_episode_steps),
        "state_variables": state_vars,
        "reward": "+1 for every timestep the pole stays within +/-12 deg and the cart within +/-2.4 m",
        "termination": "pole angle > 12 deg, cart leaves the screen, or 500 steps (truncation)",
    }


def run_random_agent(env, episodes=10, seed=None):
    """Baseline: how long does a random policy survive? (Task 1.2)"""
    rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        done = False
        total = 0
        while not done:
            obs, r, terminated, truncated, _ = env.step(env.action_space.sample())
            total += r
            done = terminated or truncated
        rewards.append(total)
    return rewards


def collect_state_statistics(env, episodes=5, seed=0):
    """Empirical ranges of each state variable under the random policy."""
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            rows.append(obs.copy())
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
    arr = np.array(rows)
    return {
        "n_samples": int(len(arr)),
        "mean": arr.mean(axis=0).round(4).tolist(),
        "std": arr.std(axis=0).round(4).tolist(),
        "min": arr.min(axis=0).round(4).tolist(),
        "max": arr.max(axis=0).round(4).tolist(),
    }
