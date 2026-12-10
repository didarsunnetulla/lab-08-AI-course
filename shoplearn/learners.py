"""The tabular learner functions from Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    # p_next is (actions, states, states): contracting the LAST axis (next state s2) with v
    # gives expected next-state value of shape (actions, states); transpose to (states, actions).
    expected_next = np.einsum("asn,n->sa", p_next, v)
    return reward + gamma * expected_next


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    # q is -inf for orders that do not fit, so argmax never picks them
    return int(np.argmax(np.where(mask[state], q[state], -np.inf)))


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    best_next = np.max(q[next_state][mask[next_state]])   # max over a' that fit in s'
    target = reward + gamma * best_next                    # no terminal state: the shop never ends
    q[state, action] += alpha * (target - q[state, action])
