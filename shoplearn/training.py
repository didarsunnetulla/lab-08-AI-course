"""Q-learning state and the day-by-day training loop."""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from .learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON


@dataclass
class TrainingRun:
    settings: Settings
    env: InventoryEnv
    agent_rng: np.random.Generator
    q: np.ndarray
    visits: np.ndarray
    days_trained: int = 0

    @classmethod
    def start(cls, settings: Settings) -> "TrainingRun":
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
        env.reset(seed=env_seed)
        mask = legal_mask(env.params)
        return cls(settings, env, np.random.default_rng(agent_seed),
                   np.where(mask, 0.0, -np.inf), np.zeros(mask.shape))

    def train(self, days: int) -> None:
        mask = legal_mask(self.env.params)
        state = self.env.get_state()["stock"]
        for _ in range(days):
            action = epsilon_greedy(self.q, state, self.settings.epsilon, mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.settings.alpha / (1.0 + self.visits[state, action] / self.settings.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            # The calendar reset comes after the update has used the day's ending stock.
            if terminated or truncated:
                state, _ = self.env.reset()
        self.days_trained += days
