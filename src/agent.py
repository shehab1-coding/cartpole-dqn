"""Stage 2-3: the DQN agent (Bellman update, training loop, validation)."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import Config
from .network import DQN
from .replay_buffer import ReplayBuffer
from .env_utils import make_env

torch.set_num_threads(1)  # tiny networks: one thread is fastest


def epsilon_at(episode, cfg):
    """Exponential decay exactly as in the brief: end + (start-end)*exp(-ep/tau)."""
    return cfg.epsilon_end + (cfg.epsilon_start - cfg.epsilon_end) * np.exp(-episode / cfg.epsilon_tau)


def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size, gamma, double_dqn=False, grad_clip=1.0,
                loss_fn="mse"):
    """One gradient step on the Bellman (TD) error -- Task 3.1.

    target = r + gamma * max_a' Q_target(s', a') * (1 - done)
    loss   = MSE(Q(s, a), target)
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states = torch.as_tensor(states, dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.int64).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
    next_states = torch.as_tensor(next_states, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)

    current_q = q_network(states).gather(1, actions)

    with torch.no_grad():
        if double_dqn:
            # Double DQN: the online net chooses the action, the target net scores it.
            next_actions = q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = target_network(next_states).gather(1, next_actions)
        else:
            next_q = target_network(next_states).max(dim=1, keepdim=True)[0]
        target_q = rewards + gamma * next_q * (1.0 - dones)

    if loss_fn == "huber":
        # Smooth-L1 clips the gradient of very large TD errors, which keeps the
        # Q-values from exploding once episodes get long (reward up to 500).
        loss = nn.SmoothL1Loss()(current_q, target_q)
    else:
        loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), grad_clip)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def validate_agent(env, q_network, episodes=5, seed=None):
    """Greedy evaluation (epsilon = 0) on a *separate* environment -- Task 3.3."""
    rewards = []
    for ep in range(episodes):
        state, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            q = q_network(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
            action = int(q.argmax(dim=1).item())
            state, r, terminated, truncated, _ = env.step(action)
            total += r
            done = terminated or truncated
        rewards.append(total)
    return float(np.mean(rewards)), rewards


def train_dqn(cfg: Config, verbose=True, arch_class=DQN):
    """Complete training pipeline -- Task 3.2.

    Returns a dict with the trained network and every curve we plot later.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    env = make_env(cfg.env_id, seed=cfg.seed)
    eval_env = make_env(cfg.env_id, seed=cfg.seed + 10_000)   # held-out evaluation

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = arch_class(state_dim, action_dim, cfg.hidden_dim)
    target_network = arch_class(state_dim, action_dim, cfg.hidden_dim)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_capacity, state_dim)

    hist = {"episode": [], "train_reward": [], "epsilon": [], "loss": [],
            "grad_steps": [], "eval_episode": [], "eval_reward": [],
            "best_eval": None, "best_eval_episode": None}

    # Model selection: keep a copy of the network with the best validation score.
    best_net, best_val, best_ep = None, -np.inf, None

    t0 = time.time()
    global_step = 0

    for episode in range(cfg.episodes):
        eps = epsilon_at(episode, cfg)
        state, _ = env.reset(seed=cfg.seed + episode)
        ep_reward, ep_losses = 0.0, []
        done = False

        while not done:
            action = q_network.act(state, eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer_done = done if cfg.truncation_as_terminal else terminated
            buffer.push(state, action, reward, next_state, buffer_done)
            state = next_state
            ep_reward += reward
            global_step += 1

            if len(buffer) >= cfg.batch_size and global_step % cfg.train_every == 0:
                ep_losses.append(train_batch(q_network, target_network, optimizer,
                                             buffer, cfg.batch_size, cfg.gamma,
                                             double_dqn=cfg.double_dqn,
                                             grad_clip=cfg.grad_clip,
                                             loss_fn=cfg.loss))

        if episode % cfg.target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        hist["episode"].append(episode)
        hist["train_reward"].append(ep_reward)
        hist["epsilon"].append(eps)
        hist["loss"].append(float(np.mean(ep_losses)) if ep_losses else np.nan)
        hist["grad_steps"].append(len(ep_losses))

        if episode % cfg.eval_every == 0 or episode == cfg.episodes - 1:
            val_reward, _ = validate_agent(eval_env, q_network, cfg.eval_episodes,
                                           seed=cfg.seed + 20_000 + episode)
            hist["eval_episode"].append(episode)
            hist["eval_reward"].append(val_reward)
            if val_reward > best_val:
                best_val, best_ep = val_reward, episode
                best_net = copy.deepcopy(q_network)
            if verbose:
                print(f"ep {episode:4d} | train {ep_reward:6.1f} | "
                      f"val {val_reward:6.1f} | eps {eps:.3f} | "
                      f"loss {hist['loss'][-1]:.4f}", flush=True)

    wall = time.time() - t0
    hist["best_eval"] = float(best_val)
    hist["best_eval_episode"] = int(best_ep)
    if best_net is not None:
        q_network = best_net
    q_network.eval()

    # Final test on seeds never used for training or model selection.
    final_val, final_rewards = validate_agent(eval_env, q_network, cfg.test_episodes,
                                             seed=cfg.seed + 60_000)
    env.close()
    eval_env.close()

    return {
        "q_network": q_network,
        "config": cfg,
        "history": hist,
        "final_eval_mean": final_val,
        "final_eval_solved_rate": float(np.mean(np.array(final_rewards) >= cfg.solved_reward)),
        "final_eval_rewards": final_rewards,
        "wall_seconds": wall,
        "total_env_steps": int(sum(hist["train_reward"])),
    }


def save_checkpoint(path, result):
    torch.save({
        "model_state_dict": result["q_network"].state_dict(),
        "config": result["config"].to_dict(),
        "history": result["history"],
        "final_eval_mean": result["final_eval_mean"],
    }, path)


def load_checkpoint(path, arch_class=DQN):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    net = arch_class(4, 2, cfg.hidden_dim)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, ckpt
