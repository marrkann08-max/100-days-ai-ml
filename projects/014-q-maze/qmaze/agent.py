"""Tabular Q-learning.

The agent keeps a table Q[row, col, action]: how much total reward it expects
if it takes that action there and acts well afterwards. After every move it
nudges one entry towards what it just saw:

    Q[s, a] += alpha * (reward + gamma * max_a' Q[s', a'] - Q[s, a])

With method="sarsa" the target uses the action it will *actually* take next
(Q[s', a'] with a' chosen epsilon-greedily) instead of the best one. SARSA
therefore learns the value of its own exploring behaviour, and keeps a safer
distance from lava while it still makes random moves.

It explores with epsilon-greedy: a random move with probability epsilon,
otherwise the best move it knows. Epsilon decays as it gets more confident.
"""
from dataclasses import dataclass

import numpy as np

from .maze import LAVA, MOVES, WALL

STEP_REWARD = -1.0      # every move costs a little, so shorter is better
WALL_REWARD = -5.0      # bumping into a wall wastes a move and hurts
LAVA_REWARD = -100.0
GOAL_REWARD = 100.0


@dataclass
class Step:
    state: tuple
    action: int
    reward: float
    next_state: tuple
    done: bool


class Agent:
    def __init__(self, grid, start, goal, alpha=0.5, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                 epsilon_decay=0.97, seed=0, method="q"):
        if method not in ("q", "sarsa"):
            raise ValueError("method must be 'q' or 'sarsa'")
        self.method = method
        self.next_action = None
        self.grid, self.start, self.goal = grid, start, goal
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.q = np.zeros(grid.shape + (4,))
        self.rng = np.random.default_rng(seed)
        self.pos = start
        self.episode = 0
        self.steps_this_episode = 0
        self.history = []                 # steps taken in each finished episode
        self.outcomes = []                # "goal", "lava" or "timeout"
        self.visits = np.zeros(grid.shape)
        self.max_steps = grid.size * 2

    def choose(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(4))
        q = self.q[state]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))     # break ties randomly

    def move(self, state, action):
        dr, dc = MOVES[action]
        nxt = (state[0] + dr, state[1] + dc)
        cell = self.grid[nxt]
        if cell == WALL:
            return state, WALL_REWARD, False
        if cell == LAVA:
            return nxt, LAVA_REWARD, True
        if nxt == self.goal:
            return nxt, GOAL_REWARD, True
        return nxt, STEP_REWARD, False

    def learn(self, s, a, r, s2, done, a2=None):
        if done:
            target = r
        elif self.method == "sarsa":
            target = r + self.gamma * self.q[s2][a2]
        else:
            target = r + self.gamma * self.q[s2].max()
        self.q[s][a] += self.alpha * (target - self.q[s][a])

    def step(self):
        s = self.pos
        a = self.next_action if self.next_action is not None else self.choose(s)
        self.next_action = None
        s2, r, done = self.move(s, a)
        if self.method == "sarsa" and not done:
            self.next_action = self.choose(s2)
        self.learn(s, a, r, s2, done, self.next_action)
        self.visits[s2] += 1
        self.steps_this_episode += 1
        if done or self.steps_this_episode >= self.max_steps:
            outcome = "goal" if s2 == self.goal else "lava" if done else "timeout"
            self.end_episode(outcome)
        else:
            self.pos = s2
        return Step(s, a, r, s2, done)

    def end_episode(self, outcome):
        self.history.append(self.steps_this_episode)
        self.outcomes.append(outcome)
        self.episode += 1
        self.steps_this_episode = 0
        self.pos = self.start
        self.next_action = None
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def run_episodes(self, n):
        target = self.episode + n
        while self.episode < target:
            self.step()

    def greedy_path(self, limit=None):
        """Follow the best known action from the start, without exploring."""
        limit = limit or self.grid.size
        path, s = [self.start], self.start
        for _ in range(limit):
            q = self.q[s]
            s2, _, done = self.move(s, int(np.argmax(q)))
            path.append(s2)
            if done or s2 == s:
                break
            s = s2
        return path

    def values(self):
        """Best Q value per cell (what the agent thinks each square is worth)."""
        v = self.q.max(axis=2)
        v[self.grid == WALL] = np.nan
        return v
