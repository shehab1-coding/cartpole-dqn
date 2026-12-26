"""Experience replay buffer (Stage 2, Task 2.1).

The brief stores transitions in a Python list of tuples.  That works, but it
copies a lot of memory and `np.array(list_of_tuples)` is slow.  This version
keeps four pre-allocated NumPy arrays and overwrites the oldest transition
when the buffer is full (a circular buffer).  The public API is identical to
the brief's (`push`, `sample`, `__len__`), so every notebook cell from the
brief keeps working.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int = 4):
        self.capacity = int(capacity)
        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self._rng = np.random.default_rng(0)

    def push(self, state, action, reward, next_state, done):
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self._rng.integers(0, self.size, size=batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx])

    def __len__(self):
        return self.size
