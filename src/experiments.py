"""Stage 5: hyper-parameter sweep, architecture comparison, buffer study."""
import itertools
import json

import numpy as np

from .config import Config
from .agent import train_dqn
from .network import ARCHITECTURES


def run_one(cfg, arch="Shallow", verbose=False):
    res = train_dqn(cfg, verbose=verbose, arch_class=ARCHITECTURES[arch])
    h = res["history"]
    tr = np.array(h["train_reward"], dtype=float)
    tail = float(tr[-20:].mean()) if len(tr) >= 20 else float(tr.mean())
    return {
        "architecture": arch,
        "lr": cfg.lr,
        "hidden_dim": cfg.hidden_dim,
        "buffer_capacity": cfg.buffer_capacity,
        "loss": cfg.loss,
        "epsilon_tau": cfg.epsilon_tau,
        "double_dqn": cfg.double_dqn,
        "episodes": cfg.episodes,
        "best_eval": round(float(h["best_eval"]), 1),
        "best_eval_episode": int(h["best_eval_episode"]),
        "final_train_mean20": round(tail, 1),
        "test_mean": round(float(res["final_eval_mean"]), 1),
        "test_solved_rate": round(float(res["final_eval_solved_rate"]), 3),
        "wall_seconds": round(float(res["wall_seconds"]), 1),
        "eval_curve": [[int(e), round(float(v), 1)] for e, v in zip(h["eval_episode"], h["eval_reward"])],
    }, res


def hyperparameter_sweep(base: Config, lrs, hidden_dims, episodes, seed_offset=100):
    rows = []
    for i, (lr, hd) in enumerate(itertools.product(lrs, hidden_dims)):
        cfg = base.with_(lr=lr, hidden_dim=hd, episodes=episodes,
                         seed=base.seed + seed_offset + i,
                         eval_every=max(episodes // 4, 1), test_episodes=20)
        print(f"[sweep] lr={lr:g} hidden={hd}", flush=True)
        row, _ = run_one(cfg)
        print(f"        best_val={row['best_eval']} test={row['test_mean']}", flush=True)
        rows.append(row)
    return rows


def architecture_comparison(base: Config, episodes, seed_offset=300):
    rows = []
    for i, name in enumerate(ARCHITECTURES):
        cfg = base.with_(episodes=episodes, seed=base.seed + seed_offset + i,
                         eval_every=max(episodes // 4, 1), test_episodes=20)
        print(f"[arch] {name}", flush=True)
        row, _ = run_one(cfg, arch=name)
        print(f"        best_val={row['best_eval']} test={row['test_mean']}", flush=True)
        rows.append(row)
    return rows


def buffer_study(base: Config, capacities, episodes, seed_offset=500):
    rows = []
    for i, cap in enumerate(capacities):
        cfg = base.with_(buffer_capacity=cap, episodes=episodes,
                         seed=base.seed + seed_offset + i,
                         eval_every=max(episodes // 4, 1), test_episodes=20)
        print(f"[buffer] capacity={cap}", flush=True)
        row, _ = run_one(cfg)
        print(f"        best_val={row['best_eval']} test={row['test_mean']}", flush=True)
        rows.append(row)
    return rows


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path
