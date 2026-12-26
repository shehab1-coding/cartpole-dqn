"""Stage 4: figures. Everything is written to disk (no plt.show needed)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .agent import epsilon_at

C_MAIN = "#1f77b4"
C_ACC = "#d62728"
C_OK = "#2ca02c"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_random_baseline(rewards, path, solved=475):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rewards, bins=min(20, max(5, len(rewards) // 2)), color=C_MAIN, edgecolor="white")
    ax.axvline(np.mean(rewards), color=C_ACC, ls="--", label=f"mean = {np.mean(rewards):.1f}")
    ax.set_xlabel("episode reward (steps survived)")
    ax.set_ylabel("number of episodes")
    ax.set_title("Stage 1 - random agent baseline")
    ax.legend()
    return _save(fig, path)


def plot_training_progress(hist, path, title="Training progress", solved=475):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ep = np.array(hist["episode"])
    tr = np.array(hist["train_reward"], dtype=float)

    axes[0, 0].plot(ep, tr, alpha=0.35, color=C_MAIN)
    axes[0, 0].set_title("Training reward per episode")
    axes[0, 0].set_xlabel("episode"); axes[0, 0].set_ylabel("reward")

    w = 20
    if len(tr) >= w:
        ma = np.convolve(tr, np.ones(w) / w, mode="valid")
        axes[0, 1].plot(ep[w - 1:], ma, color=C_ACC, lw=2)
    axes[0, 1].set_title(f"Moving average (window={w})")
    axes[0, 1].set_xlabel("episode"); axes[0, 1].set_ylabel("average reward")

    ve = np.array(hist["eval_episode"]); vr = np.array(hist["eval_reward"])
    axes[1, 0].plot(ve, vr, "o-", color=C_OK, lw=1.6, ms=4)
    axes[1, 0].axhline(solved, color=C_ACC, ls="--", lw=1.2, label="solved threshold (475)")
    axes[1, 0].set_ylim(0, 520)
    axes[1, 0].set_title("Validation reward (greedy, held-out seeds)")
    axes[1, 0].set_xlabel("training episode"); axes[1, 0].set_ylabel("avg validation reward")
    axes[1, 0].legend(fontsize=8)

    loss = np.array(hist["loss"], dtype=float)
    axes[1, 1].plot(ep, loss, color="#555555", lw=1)
    axes[1, 1].set_title("Training loss (mean TD-error^2 per episode)")
    axes[1, 1].set_xlabel("episode"); axes[1, 1].set_ylabel("loss")
    axes[1, 1].set_yscale("symlog", linthresh=1e-3)

    fig.suptitle(title, fontsize=12)
    return _save(fig, path)


def plot_epsilon_curve(cfg, path):
    eps_ep = np.arange(cfg.episodes)
    vals = [epsilon_at(e, cfg) for e in eps_ep]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(eps_ep, vals, color=C_MAIN, lw=2)
    ax.axhline(cfg.epsilon_end, color=C_ACC, ls="--", label=f"epsilon_end = {cfg.epsilon_end}")
    ax.set_xlabel("episode"); ax.set_ylabel("epsilon")
    ax.set_title("Exploration schedule (epsilon-greedy decay)")
    ax.legend()
    return _save(fig, path)


@torch.no_grad()
def _grid(net, positions, angles):
    P, A = np.meshgrid(positions, angles, indexing="ij")
    states = np.stack([P.ravel(), np.zeros(P.size), A.ravel(), np.zeros(P.size)], axis=1).astype(np.float32)
    q = net(torch.from_numpy(states))
    acts = q.argmax(dim=1).numpy().reshape(P.shape)
    diff = (q[:, 1] - q[:, 0]).numpy().reshape(P.shape)
    return acts, diff


def plot_policy_grid(net, path, n=25, title="Learned policy in state space"):
    positions = np.linspace(-2.4, 2.4, n)
    angles = np.linspace(-0.21, 0.21, n)
    acts, diff = _grid(net, positions, angles)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    im0 = axes[0].imshow(acts.T, origin="lower", cmap="coolwarm", aspect="auto",
                         extent=[-2.4, 2.4, -0.21, 0.21])
    axes[0].set_title("Greedy action (0 = push left, 1 = push right)")
    axes[0].set_xlabel("cart position (m)"); axes[0].set_ylabel("pole angle (rad)")
    fig.colorbar(im0, ax=axes[0], ticks=[0, 1])

    im1 = axes[1].imshow(diff.T, origin="lower", cmap="viridis", aspect="auto",
                         extent=[-2.4, 2.4, -0.21, 0.21])
    axes[1].set_title("Q(right) - Q(left): confidence margin")
    axes[1].set_xlabel("cart position (m)"); axes[1].set_ylabel("pole angle (rad)")
    fig.colorbar(im1, ax=axes[1])

    fig.suptitle(title, fontsize=12)
    return _save(fig, path)


def plot_comparison(curves, path, solved=475):
    """curves: dict name -> (eval_episodes, eval_rewards)"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, (e, v) in curves.items():
        ax.plot(e, v, "o-", ms=3, lw=1.5, label=name)
    ax.axhline(solved, color=C_ACC, ls="--", lw=1.2, label="solved threshold (475)")
    ax.set_ylim(0, 520)
    ax.set_xlabel("training episode"); ax.set_ylabel("validation reward")
    ax.set_title("Baseline vs. tuned configuration (held-out validation)")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_sweep_heatmap(rows, lrs, hidden_dims, path):
    grid = np.full((len(lrs), len(hidden_dims)), np.nan)
    for r in rows:
        i, j = lrs.index(r["lr"]), hidden_dims.index(r["hidden_dim"])
        grid[i, j] = r["best_eval"]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    im = ax.imshow(grid, cmap="viridis", aspect="auto", vmin=0, vmax=500)
    ax.set_xticks(range(len(hidden_dims)), [str(h) for h in hidden_dims])
    ax.set_yticks(range(len(lrs)), [f"{lr:g}" for lr in lrs])
    ax.set_xlabel("hidden_dim"); ax.set_ylabel("learning rate")
    ax.set_title("Stage 5 - best validation reward per (lr, hidden_dim)")
    for i in range(len(lrs)):
        for j in range(len(hidden_dims)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] < 300 else "black", fontsize=10)
    fig.colorbar(im, ax=ax, label="best validation reward")
    return _save(fig, path)


def plot_architecture_comparison(rows, path):
    names = [r["architecture"] for r in rows]
    best = [r["best_eval"] for r in rows]
    test = [r["test_mean"] for r in rows]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(x - w / 2, best, w, label="best validation", color=C_MAIN)
    ax.bar(x + w / 2, test, w, label="held-out test mean", color=C_OK)
    ax.axhline(475, color=C_ACC, ls="--", lw=1.2, label="solved threshold")
    ax.set_xticks(x, names); ax.set_ylim(0, 520)
    ax.set_ylabel("episode reward")
    ax.set_title("Stage 5 - architecture comparison")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_buffer_effect(rows, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    sizes = [r["buffer_capacity"] for r in rows]
    ax.plot(sizes, [r["best_eval"] for r in rows], "o-", color=C_MAIN, label="best validation")
    ax.plot(sizes, [r["test_mean"] for r in rows], "s--", color=C_OK, label="test mean")
    ax.axhline(475, color=C_ACC, ls="--", lw=1.2, label="solved threshold")
    ax.set_xscale("log")
    ax.set_xlabel("replay buffer capacity"); ax.set_ylabel("reward"); ax.set_ylim(0, 520)
    ax.set_title("Stage 5 - effect of replay buffer size")
    ax.legend(fontsize=8)
    return _save(fig, path)
