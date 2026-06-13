"""
random_agent.py — Agent koji bira uniformno slučajan legalan potez.

Služi kao najjednostavniji baseline u eksperimentima: svaki ozbiljan
algoritam mora ubjedljivo da ga pobjeđuje, inače nešto nije u redu.
"""

import random

from .base_agent import Agent


class RandomAgent(Agent):
    def __init__(self, name="Random", seed=None):
        super().__init__(name)
        # Sopstveni generator (a ne globalni random) radi reproducibilnosti
        self.rng = random.Random(seed)

    def select_action(self, state):
        return self.rng.choice(state.legal_actions())
