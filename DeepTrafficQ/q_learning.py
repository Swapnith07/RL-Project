# qlearning.py

import numpy as np
import random

class QLearningAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size  # We'll discretize state into buckets
        self.action_size = action_size
        self.q_table = {}
        self.alpha = 0.1      # learning rate
        self.gamma = 0.75     # discount factor
        self.epsilon = 0.1    # exploration rate

    def discretize_state(self, state):
        """
        Convert continuous state into discrete bucket index.
        Handles malformed or incomplete states gracefully.
        """
        try:
            # Validate state structure
            if not isinstance(state, (list, tuple)) or len(state) != 3:
                print("⚠️ Invalid state format:", state)
                return (0, 0, 0, 0, 0)  # fallback state

            pos, vel, sig = state

            # Validate and reshape each component to 2D
            if not isinstance(pos, np.ndarray):
                print("⚠️ Position matrix not numpy array:", type(pos))
                pos = np.zeros((12,12))
            else:
                if pos.ndim == 4:  # e.g., (1,12,12,1)
                    pos = np.squeeze(pos)  # → (12,12)
                elif pos.ndim == 3:  # e.g., (1,12,12)
                    pos = pos[0]  # → (12,12)
                elif pos.ndim != 2:
                    print("⚠️ Position matrix wrong dim:", pos.ndim)
                    pos = np.zeros((12,12))

            if not isinstance(vel, np.ndarray):
                print("⚠️ Velocity matrix not numpy array:", type(vel))
                vel = np.zeros((12,12))
            else:
                if vel.ndim == 4:
                    vel = np.squeeze(vel)
                elif vel.ndim == 3:
                    vel = vel[0]
                elif vel.ndim != 2:
                    print("⚠️ Velocity matrix wrong dim:", vel.ndim)
                    vel = np.zeros((12,12))

            if not isinstance(sig, np.ndarray):
                print("⚠️ Signal light not numpy array:", type(sig))
                sig = np.array([[0, 1]])
            else:
                if sig.ndim == 3:  # e.g., (1,2,1)
                    sig = sig[0]  # → (2,1)
                elif sig.ndim == 2:  # already good
                    pass
                else:
                    print("⚠️ Signal light wrong dim:", sig.ndim)
                    sig = np.array([[0, 1]])

            # Extract densities from position matrices (each 12x12)
            density_1 = np.sum(pos[0]) if pos.shape[0] >= 1 else 0  # road 1si
            density_2 = np.sum(pos[1]) if pos.shape[0] >= 2 else 0  # road 2si
            density_3 = np.sum(pos[2]) if pos.shape[0] >= 3 else 0  # road 3si
            density_4 = np.sum(pos[3]) if pos.shape[0] >= 4 else 0  # road 4si

            # Signal state: [1,0] or [0,1]
            signal = int(sig[0][0]) if sig.shape[0] >= 1 and sig.shape[1] >= 1 else 0

            # Discretize densities into 3 bins: low(0), medium(1), high(2)
            def bin_density(d):
                if d < 3:
                    return 0
                elif d < 6:
                    return 1
                else:
                    return 2

            b1 = bin_density(density_1)
            b2 = bin_density(density_2)
            b3 = bin_density(density_3)
            b4 = bin_density(density_4)

            # Create state tuple: (b1, b2, b3, b4, signal)
            state_key = (b1, b2, b3, b4, signal)

            if state_key not in self.q_table:
                self.q_table[state_key] = np.zeros(self.action_size)

            return state_key

        except Exception as e:
            print(f"❌ Error in discretize_state: {e}")
            return (0, 0, 0, 0, 0)  # safe fallback

    def act(self, state):
        state_key = self.discretize_state(state)
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        return np.argmax(self.q_table[state_key])

    def learn(self, state, action, reward, next_state, done):
        state_key = self.discretize_state(state)
        next_state_key = self.discretize_state(next_state)

        old_value = self.q_table[state_key][action]
        next_max = np.max(self.q_table[next_state_key])

        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        self.q_table[state_key][action] = new_value

    def save(self, filename):
        np.save(filename, self.q_table)

    def load(self, filename):
        try:
            self.q_table = np.load(filename, allow_pickle=True).item()
        except FileNotFoundError:
            print("No Q-table found, starting fresh.")