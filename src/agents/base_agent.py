"""
base_agent.py — Apstraktna bazna klasa svih agenata.

Svaki agent implementira select_action(state). Metoda choose(state) poziva
select_action i dodatno mjeri vrijeme odlučivanja.
"""


from abc import ABC, abstractmethod
from time import perf_counter


class Agent(ABC):
    """Bazni agent: zna da izabere potez za dato stanje igre."""

    def __init__(self, name):
        self.name = name
        # Popunjava se pri svakom pozivu choose(); agenti mogu dodati
        # sopstvene ključeve (npr. MCTS dodaje statistiku po potezu).
        self.last_decision_info = {}

    @abstractmethod
    def select_action(self, state):
        """Vraća izabrani (legalan) potez za dato, neterminalno stanje."""

    def choose(self, state):
        """Bira potez i mjeri vrijeme odlučivanja (perf_counter)."""
        self.last_decision_info = {}
        start = perf_counter()
        action = self.select_action(state)
        self.last_decision_info["time_seconds"] = perf_counter() - start
        return action

    def __repr__(self):
        return f"{self.__class__.__name__}({self.name!r})"
