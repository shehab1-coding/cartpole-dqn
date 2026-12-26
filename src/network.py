"""Q-network architectures (Stage 2 Task 2.2 and Stage 5 Task 5.2)."""
import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """The brief's architecture: 4 -> 128 -> 128 -> 2."""

    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy action selection (explore vs. exploit)."""
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            q = self.forward(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())


class DeepDQN(DQN):
    """4 -> 256 -> 128 -> 64 -> 2 (more depth, fewer units per layer)."""

    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        nn.Module.__init__(self)
        self.state_dim, self.action_dim = state_dim, action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """4 -> 512 -> 2 (one very wide hidden layer)."""

    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        nn.Module.__init__(self)
        self.state_dim, self.action_dim = state_dim, action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, action_dim),
        )


ARCHITECTURES = {"Shallow": DQN, "Deep": DeepDQN, "Wide": WideDQN}
