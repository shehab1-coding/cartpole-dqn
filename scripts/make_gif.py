#!/usr/bin/env python3
"""Render a greedy rollout of a trained agent to a GIF (Stage 4, deliverable 3)."""
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.env_utils import make_env


@torch.no_grad()
def render_greedy_gif(net, path, seed=12345, fps=30, max_steps=500):
    env = make_env("CartPole-v1", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames, steps, done = [], 0, False
    while not done and steps < max_steps:
        frames.append(env.render())
        q = net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        action = int(q.argmax(dim=1).item())
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
    env.close()
    imageio.mimsave(path, frames, fps=fps, loop=0)
    return steps


if __name__ == "__main__":
    from src.agent import load_checkpoint
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "cartpole_dqn_tuned.pth")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "cartpole_trained_agent.gif")
    net, _ = load_checkpoint(ckpt)
    print("steps:", render_greedy_gif(net, out))
