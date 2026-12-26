#!/usr/bin/env python3
"""Run the whole project end to end and write every artifact into results/.

    python scripts/run_all.py                    # everything (~8 min on 1 CPU core)
    python scripts/run_all.py --quick            # fast smoke run
    python scripts/run_all.py --only train       # Stage 1-4 only
    python scripts/run_all.py --only sweep       # Stage 5 hyper-parameter sweep
    python scripts/run_all.py --only arch        # Stage 5 architecture comparison
    python scripts/run_all.py --only buffer      # Stage 5 buffer-size study
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Config
from src.env_utils import make_env, describe_env, run_random_agent, collect_state_statistics
from src.agent import train_dqn, save_checkpoint
from src import plotting
from src.experiments import (hyperparameter_sweep, architecture_comparison,
                             buffer_study, save_json)
from scripts.make_gif import render_greedy_gif

RESULTS = os.path.join(ROOT, "results")


def merge_summary(**kw):
    path = os.path.join(RESULTS, "summary.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update(kw)
    save_json(data, path)
    return data


def stage1():
    print("== Stage 1: environment & random baseline ==", flush=True)
    env = make_env("CartPole-v1", seed=0)
    desc = describe_env(env)
    random_rewards = run_random_agent(env, episodes=100, seed=1000)
    stats = collect_state_statistics(env, episodes=5, seed=0)
    env.close()
    block = {
        "env": desc,
        "random_baseline": {
            "episodes": len(random_rewards),
            "mean": round(float(np.mean(random_rewards)), 2),
            "std": round(float(np.std(random_rewards)), 2),
            "min": float(np.min(random_rewards)),
            "max": float(np.max(random_rewards)),
            "rewards": [float(r) for r in random_rewards],
        },
        "state_statistics_random_policy": stats,
    }
    plotting.plot_random_baseline(random_rewards, os.path.join(RESULTS, "stage1_random_baseline.png"))
    save_json(block, os.path.join(RESULTS, "stage1_env.json"))
    print("random baseline mean:", block["random_baseline"]["mean"], flush=True)
    return block


def stage_train(n_ep):
    base_cfg = Config(episodes=n_ep, eval_every=max(n_ep // 20, 10))
    print(f"== Stage 2-3: baseline DQN, {n_ep} episodes, brief defaults ==", flush=True)
    base = train_dqn(base_cfg, verbose=False)
    save_checkpoint(os.path.join(RESULTS, "cartpole_dqn_baseline.pth"), base)
    plotting.plot_training_progress(base["history"],
                                    os.path.join(RESULTS, "stage4_baseline_curves.png"),
                                    title=f"Baseline (brief defaults) - {n_ep} episodes")
    plotting.plot_epsilon_curve(base_cfg, os.path.join(RESULTS, "stage4_epsilon.png"))
    plotting.plot_policy_grid(base["q_network"], os.path.join(RESULTS, "stage4_baseline_policy.png"),
                              title="Baseline agent - learned policy")
    base_block = {
        "config": base_cfg.to_dict(),
        "best_validation": base["history"]["best_eval"],
        "best_validation_episode": base["history"]["best_eval_episode"],
        "test_mean_100_episodes": round(float(base["final_eval_mean"]), 1),
        "test_solved_rate": round(float(base["final_eval_solved_rate"]), 3),
        "wall_seconds": round(float(base["wall_seconds"]), 1),
        "total_env_steps": base["total_env_steps"],
        "eval_curve": [[int(e), round(float(v), 1)] for e, v in
                       zip(base["history"]["eval_episode"], base["history"]["eval_reward"])],
    }
    print("baseline:", {k: v for k, v in base_block.items() if k != "eval_curve"}, flush=True)

    print("== Stage 3-4: tuned configuration ==", flush=True)
    tuned_cfg = Config(episodes=n_ep, eval_every=max(n_ep // 20, 10),
                       epsilon_tau=100.0, loss="huber", grad_clip=10.0,
                       buffer_capacity=50_000, truncation_as_terminal=False, seed=1)
    tuned = train_dqn(tuned_cfg, verbose=False)
    save_checkpoint(os.path.join(RESULTS, "cartpole_dqn_tuned.pth"), tuned)
    plotting.plot_training_progress(tuned["history"],
                                    os.path.join(RESULTS, "stage4_tuned_curves.png"),
                                    title=f"Tuned configuration - {n_ep} episodes")
    plotting.plot_policy_grid(tuned["q_network"], os.path.join(RESULTS, "stage4_tuned_policy.png"),
                              title="Tuned agent - learned policy")
    plotting.plot_comparison({
        "baseline (brief defaults)": (base["history"]["eval_episode"], base["history"]["eval_reward"]),
        "tuned": (tuned["history"]["eval_episode"], tuned["history"]["eval_reward"]),
    }, os.path.join(RESULTS, "stage4_baseline_vs_tuned.png"))
    tuned_block = {
        "config": tuned_cfg.to_dict(),
        "best_validation": tuned["history"]["best_eval"],
        "best_validation_episode": tuned["history"]["best_eval_episode"],
        "test_mean_100_episodes": round(float(tuned["final_eval_mean"]), 1),
        "test_solved_rate": round(float(tuned["final_eval_solved_rate"]), 3),
        "wall_seconds": round(float(tuned["wall_seconds"]), 1),
        "total_env_steps": tuned["total_env_steps"],
        "test_rewards": [float(x) for x in tuned["final_eval_rewards"]],
        "eval_curve": [[int(e), round(float(v), 1)] for e, v in
                       zip(tuned["history"]["eval_episode"], tuned["history"]["eval_reward"])],
    }
    print("tuned:", {k: v for k, v in tuned_block.items() if k not in ("eval_curve", "test_rewards")}, flush=True)

    print("== Stage 4: greedy rollout GIF ==", flush=True)
    gif_len = render_greedy_gif(tuned["q_network"],
                                os.path.join(RESULTS, "cartpole_trained_agent.gif"),
                                seed=12345, fps=30)
    print("gif steps:", gif_len, flush=True)
    return base_block, tuned_block, {"path": "results/cartpole_trained_agent.gif", "steps": gif_len}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="all", choices=["all", "train", "sweep", "arch", "buffer"])
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--sweep-episodes", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    only = args.only
    n_ep = args.episodes or (150 if args.quick else 500)
    sw_ep = args.sweep_episodes or (80 if args.quick else 150)
    tuned_cfg = Config(episodes=n_ep, epsilon_tau=100.0, loss="huber", grad_clip=10.0,
                       buffer_capacity=50_000, truncation_as_terminal=False, seed=1)

    if only in ("all", "train"):
        s1 = stage1()
        base_b, tuned_b, gif = stage_train(n_ep)
        merge_summary(stage1=s1, baseline=base_b, tuned=tuned_b, gif=gif,
                      started=time.strftime("%Y-%m-%d %H:%M:%S"))

    if only in ("all", "sweep"):
        print("== Stage 5: hyper-parameter sweep ==", flush=True)
        lrs, hds = [1e-2, 1e-3, 1e-4], [64, 128, 256]
        sweep = hyperparameter_sweep(tuned_cfg, lrs, hds, episodes=sw_ep)
        save_json(sweep, os.path.join(RESULTS, "stage5_sweep.json"))
        plotting.plot_sweep_heatmap(sweep, lrs, hds, os.path.join(RESULTS, "stage5_sweep_heatmap.png"))
        merge_summary(sweep={"episodes": sw_ep, "lrs": lrs, "hidden_dims": hds, "rows": sweep})

    if only in ("all", "arch"):
        print("== Stage 5: architecture comparison ==", flush=True)
        arch = architecture_comparison(tuned_cfg, episodes=sw_ep)
        save_json(arch, os.path.join(RESULTS, "stage5_architectures.json"))
        plotting.plot_architecture_comparison(arch, os.path.join(RESULTS, "stage5_architectures.png"))
        merge_summary(architectures={"episodes": sw_ep, "rows": arch})

    if only in ("all", "buffer"):
        print("== Stage 5: buffer size study ==", flush=True)
        buf = buffer_study(tuned_cfg, [1_000, 10_000, 50_000], episodes=sw_ep)
        save_json(buf, os.path.join(RESULTS, "stage5_buffer.json"))
        plotting.plot_buffer_effect(buf, os.path.join(RESULTS, "stage5_buffer.png"))
        merge_summary(buffer={"episodes": sw_ep, "rows": buf})

    merge_summary(finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    print("done ->", os.path.join(RESULTS, "summary.json"), flush=True)


if __name__ == "__main__":
    main()
