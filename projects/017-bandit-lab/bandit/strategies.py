"""Multi-armed bandits: which headline should a news site show?

Each arm is a headline with a hidden click rate. Every visitor sees one
headline and clicks or doesn't. A strategy has to balance *exploring* (trying
headlines it's unsure about) with *exploiting* (showing the one that looks best).
Regret = clicks lost compared with always showing the truly best headline.
"""
import numpy as np


class Strategy:
    name = "base"

    def __init__(self, arms, rng):
        self.arms = arms
        self.rng = rng
        self.pulls = np.zeros(arms)
        self.wins = np.zeros(arms)

    def choose(self):
        raise NotImplementedError

    def update(self, arm, reward):
        self.pulls[arm] += 1
        self.wins[arm] += reward

    def estimates(self):
        return np.divide(self.wins, self.pulls, out=np.zeros(self.arms), where=self.pulls > 0)


class Random(Strategy):
    name = "random"

    def choose(self):
        return int(self.rng.integers(self.arms))


class EpsilonGreedy(Strategy):
    """Explore at random 10% of the time, otherwise show the best so far."""
    name = "epsilon-greedy"

    def __init__(self, arms, rng, epsilon=0.1):
        super().__init__(arms, rng)
        self.epsilon = epsilon

    def choose(self):
        if self.rng.random() < self.epsilon or self.pulls.min() == 0:
            untried = np.flatnonzero(self.pulls == 0)
            return int(untried[0]) if len(untried) else int(self.rng.integers(self.arms))
        return int(np.argmax(self.estimates()))


class UCB1(Strategy):
    """Optimism: pick the arm with the highest plausible rate (estimate + uncertainty bonus)."""
    name = "UCB1"

    def choose(self):
        untried = np.flatnonzero(self.pulls == 0)
        if len(untried):
            return int(untried[0])
        t = self.pulls.sum()
        return int(np.argmax(self.estimates() + np.sqrt(2 * np.log(t) / self.pulls)))


class UCB1Tuned(Strategy):
    """UCB1 with a variance-aware bonus (Auer et al., 2002).

    UCB1's bonus assumes the worst possible spread of rewards. For a headline
    clicked 5% of the time the real variance is p(1 - p) ~ 0.05, far below the
    0.25 maximum, so the bonus can shrink a lot and it stops re-checking losers.
    """
    name = "UCB1-Tuned"

    def choose(self):
        untried = np.flatnonzero(self.pulls == 0)
        if len(untried):
            return int(untried[0])
        t = self.pulls.sum()
        mean = self.estimates()
        log_term = np.log(t) / self.pulls
        variance = mean * (1 - mean) + np.sqrt(2 * log_term)        # Bernoulli variance plus its own uncertainty
        return int(np.argmax(mean + np.sqrt(log_term * np.minimum(0.25, variance))))


class Thompson(Strategy):
    """Keep a Beta belief per arm; sample one plausible rate from each and play the best sample."""
    name = "Thompson"

    def __init__(self, arms, rng, discount=1.0):
        super().__init__(arms, rng)
        self.alpha = np.ones(arms)          # 1 + clicks
        self.beta = np.ones(arms)           # 1 + no-clicks
        self.discount = discount            # < 1 slowly forgets old evidence (for drifting rates)

    def choose(self):
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.discount < 1:
            self.alpha = 1 + (self.alpha - 1) * self.discount
            self.beta = 1 + (self.beta - 1) * self.discount
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward


class DiscountedThompson(Thompson):
    name = "Thompson (forgetting)"

    def __init__(self, arms, rng):
        super().__init__(arms, rng, discount=0.999)


STRATEGIES = [Random, EpsilonGreedy, UCB1, Thompson, DiscountedThompson]


class World:
    """Hidden click rates. With drift > 0, the rates wander over time (tastes change)."""

    def __init__(self, rates, rng, drift=0.0):
        self.rates = np.array(rates, float)
        self.rng = rng
        self.drift = drift

    def pull(self, arm):
        return int(self.rng.random() < self.rates[arm])

    def tick(self):
        if self.drift:
            self.rates = np.clip(self.rates + self.rng.normal(0, self.drift, len(self.rates)), 0.01, 0.6)


def headlines(rng, arms=6):
    return rng.uniform(0.02, 0.15, arms)


def simulate(strategy_cls, rates, steps, seed, drift=0.0):
    """Cumulative regret after each visitor."""
    rng = np.random.default_rng(seed)
    world = World(rates, np.random.default_rng(seed + 10_000), drift)
    s = strategy_cls(len(rates), rng)
    regret = np.zeros(steps)
    total = 0.0
    for t in range(steps):
        arm = s.choose()
        s.update(arm, world.pull(arm))
        total += world.rates.max() - world.rates[arm]
        regret[t] = total
        world.tick()
    return regret
