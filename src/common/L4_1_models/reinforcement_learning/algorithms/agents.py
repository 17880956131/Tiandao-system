import numpy as np


from common.L3_0_base import BaseModule
class QLearningAgent(BaseModule):
    def __init__(self, state_dim: int, action_dim: int, learning_rate: float = 0.01,
                 gamma: float = 0.99, epsilon: float = 0.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table: dict = {}

    def _state_key(self, state):
        if isinstance(state, np.ndarray):
            state = state.flatten()
        return tuple(round(float(v), 3) for v in (state[:16] if hasattr(state, '__len__') else [state]))

    def get_action(self, state):
        key = self._state_key(state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.action_dim)
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        return int(np.argmax(self.q_table[key]))

    def update(self, state, action, reward, next_state, done):
        key = self._state_key(state)
        next_key = self._state_key(next_state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.action_dim)
        if next_key not in self.q_table:
            self.q_table[next_key] = np.zeros(self.action_dim)
        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[next_key])
        self.q_table[key][action] += self.lr * (target - self.q_table[key][action])
        if len(self.q_table) > 5000:
            oldest = min(self.q_table.keys(), key=lambda k: np.sum(np.abs(self.q_table[k])))
            del self.q_table[oldest]


class DQNAgent(BaseModule):
    def __init__(self, state_dim: int, action_dim: int, learning_rate: float = 0.001,
                 gamma: float = 0.99, epsilon: float = 1.0, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01, buffer_size: int = 100000, batch_size: int = 64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.replay_buffer: list = []
        self._build_network()

    def _build_network(self):
        scale1 = np.sqrt(2.0 / (self.state_dim + 128))
        scale2 = np.sqrt(2.0 / (128 + 64))
        scale3 = np.sqrt(2.0 / (64 + self.action_dim))
        self.W1 = np.random.randn(self.state_dim, 128).astype(np.float32) * scale1
        self.b1 = np.zeros(128, dtype=np.float32)
        self.W2 = np.random.randn(128, 64).astype(np.float32) * scale2
        self.b2 = np.zeros(64, dtype=np.float32)
        self.W3 = np.random.randn(64, self.action_dim).astype(np.float32) * scale3
        self.b3 = np.zeros(self.action_dim, dtype=np.float32)

    def _forward(self, state):
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        h1 = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        h2 = np.maximum(np.dot(h1, self.W2) + self.b2, 0)
        return np.dot(h2, self.W3) + self.b3, (x, h1, h2)

    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        q_values, _ = self._forward(state)
        return int(np.argmax(q_values))

    def update(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))
        if len(self.replay_buffer) > self.buffer_size:
            self.replay_buffer.pop(0)
        if len(self.replay_buffer) >= self.batch_size:
            self._train_batch()

    def _train_batch(self):
        indices = np.random.choice(len(self.replay_buffer), size=self.batch_size, replace=False)
        lr = self.lr
        for idx in indices:
            s, a, r, ns, d = self.replay_buffer[idx]
            _, (x, h1, h2) = self._forward(s)
            q_next_vals, _ = self._forward(ns)
            target_q = r if d else r + self.gamma * np.max(q_next_vals)

            q_vals = np.dot(h2, self.W3) + self.b3
            error = np.zeros(self.action_dim)
            error[a] = target_q - q_vals[a]

            dW3 = np.outer(h2, error) * lr
            db3 = error * lr
            dh2 = np.dot(error, self.W3.T)
            dz2 = dh2 * (h2 > 0).astype(np.float32)
            dW2 = np.outer(h1, dz2) * lr
            db2 = dz2 * lr
            dh1 = np.dot(dz2, self.W2.T)
            dz1 = dh1 * (h1 > 0).astype(np.float32)
            dW1 = np.outer(x, dz1) * lr
            db1 = dz1 * lr

            self.W3 += dW3; self.b3 += db3
            self.W2 += dW2; self.b2 += db2
            self.W1 += dW1; self.b1 += db1

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(self):
        if len(self.replay_buffer) >= self.batch_size:
            self._train_batch()


class PolicyGradientAgent(BaseModule):
    def __init__(self, state_dim: int, action_dim: int, learning_rate: float = 0.001, gamma: float = 0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self._build_policy()

    def _build_policy(self):
        scale = np.sqrt(2.0 / (self.state_dim + self.action_dim))
        self.W = np.random.randn(self.state_dim, self.action_dim).astype(np.float32) * scale
        self.b = np.zeros(self.action_dim, dtype=np.float32)

    def _softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def get_action(self, state):
        x = np.asarray(state, dtype=np.float32).flatten()[:self.state_dim]
        logits = np.dot(x, self.W) + self.b
        probs = self._softmax(logits)
        return int(np.random.choice(self.action_dim, p=probs))

    def update(self, states, actions, rewards):
        if len(states) < 2:
            return
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns = np.array(returns, dtype=np.float32)
        returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
        for i in range(len(states) - 1):
            x = np.asarray(states[i], dtype=np.float32).flatten()[:self.state_dim]
            logits = np.dot(x, self.W) + self.b
            probs = self._softmax(logits)
            act = actions[i] if isinstance(actions[i], int) else int(actions[i])
            grad = -probs.copy()
            grad[act] += 1.0
            self.W += self.lr * returns[i] * np.outer(x, grad)
            self.b += self.lr * returns[i] * grad
