#!/usr/bin/env python3
"""Matched-configuration seed study.

Same Config, same budget, only `seed` changes. This is the evidence behind the
claim "run-to-run variance is large"; without it the claim would be an inference
from two runs that also differed in five other settings.

    python scripts/seed_study.py --seeds 3 7
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Config
from src.agent import train_dqn

RESULTS = os.path.join(ROOT, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[3, 7])
    ap.add_argument("--episodes", type=int, default=500)
    args = ap.parse_args()

    path = os.path.join(RESULTS, "stage5_seeds.json")
    data = json.load(open(path)) if os.path.exists(path) else {"config_note": "", "runs": []}
    data["config_note"] = ("Baseline configuration from src/config.py defaults "
                           "(episodes, lr, buffer, loss, epsilon schedule identical). "
                           "Only the seed field changes between runs.")
    for s in args.seeds:
        cfg = Config(episodes=args.episodes, seed=s, eval_every=max(args.episodes // 20, 10))
        print(f"[seed] {s}", flush=True)
        res = train_dqn(cfg, verbose=False)
        row = {
            "seed": s,
            "episodes": args.episodes,
            "best_validation": round(float(res["history"]["best_eval"]), 1),
            "best_validation_episode": int(res["history"]["best_eval_episode"]),
            "test_mean_100": round(float(res["final_eval_mean"]), 1),
            "test_solved_rate": round(float(res["final_eval_solved_rate"]), 3),
            "wall_seconds": round(float(res["wall_seconds"]), 1),
        }
        data["runs"] = [r for r in data["runs"] if r["seed"] != s] + [row]
        data["runs"].sort(key=lambda r: r["seed"])
        json.dump(data, open(path, "w"), indent=2)
        print("   ", row, flush=True)

    vals = [r["test_mean_100"] for r in data["runs"]]
    import statistics
    data["summary"] = {"n": len(vals), "mean": round(statistics.mean(vals), 1),
                       "min": min(vals), "max": max(vals),
                       "spread": round(max(vals) - min(vals), 1)}
    json.dump(data, open(path, "w"), indent=2)
    print("summary:", data["summary"], flush=True)


if __name__ == "__main__":
    main()
