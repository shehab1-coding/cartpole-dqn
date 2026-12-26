"""Fast sanity checks: the pieces fit together and the shapes are right."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from src.config import Config
from src.replay_buffer import ReplayBuffer
from src.network import DQN, DeepDQN, WideDQN
from src.env_utils import make_env, run_random_agent
from src.agent import train_batch, train_dqn


def test_env():
    env = make_env("CartPole-v1", seed=0)
    assert env.observation_space.shape == (4,)
    assert env.action_space.n == 2
    r = run_random_agent(env, episodes=3, seed=0)
    assert len(r) == 3 and all(x > 0 for x in r)
    env.close()


def test_buffer_wraps():
    b = ReplayBuffer(3, 4)
    for i in range(5):
        b.push(np.zeros(4), 0, 1.0, np.zeros(4), False)
    assert len(b) == 3
    s, a, r, ns, d = b.sample(2)
    assert s.shape == (2, 4) and a.shape == (2,)


def test_networks_forward():
    for cls in (DQN, DeepDQN, WideDQN):
        net = cls(4, 2, 64)
        out = net(torch.zeros(3, 4))
        assert out.shape == (3, 2)
        assert net.act(np.zeros(4), 0.0) in (0, 1)


def test_train_batch_reduces_error_shape():
    net, tgt = DQN(4, 2, 32), DQN(4, 2, 32)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    b = ReplayBuffer(100, 4)
    for _ in range(100):
        b.push(np.random.randn(4), np.random.randint(2), 1.0, np.random.randn(4), False)
    loss = train_batch(net, tgt, opt, b, 32, 0.99)
    assert np.isfinite(loss)


def test_short_training_run():
    res = train_dqn(Config(episodes=5, eval_every=5, eval_episodes=1, test_episodes=2),
                    verbose=False)
    assert res["final_eval_mean"] > 0
    assert len(res["history"]["train_reward"]) == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all tests passed")
