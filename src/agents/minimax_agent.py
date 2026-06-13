"""
minimax_agent.py — Optimalni protivnik: negamax + transpoziciona tabela.

Iks-Oks je dovoljno mala igra (5478 dostižnih stanja) da se može riješiti
egzaktno, pa Minimax agent služi kao TEORIJSKI OPTIMALAN benchmark za MCTS:
protiv njega niko ne može pobijediti, a svaki poraz MCTS-a je dokaz
suboptimalne odluke.

Implementacione napomene:
- Negamax formulacija: vrijednost stanja se uvijek računa iz ugla igrača
  koji je NA POTEZU, pa je vrijednost za roditelja  -negamax(dijete).
- Transpoziciona tabela (keš): svako stanje se rješava tačno jednom, čime
  složenost pada sa O(b!) na O(broj stanja) = O(5478). Keš preživljava
  između poteza i između partija.
- Skor uključuje dubinu (WIN_SCORE - broj_poteza): agent preferira bržu
  pobjedu i što kasniji poraz, što odgovara "razumnoj" optimalnoj igri.
  Pošto je dubina jednaka broju figura na tabli, vrijednost zavisi samo
  od stanja, pa je keširanje korektno.
"""

import random

from .base_agent import Agent
from ..game.board import EMPTY, NUM_CELLS

WIN_SCORE = 10


class MinimaxAgent(Agent):
    def __init__(self, name="Minimax", seed=None):
        super().__init__(name)
        self.rng = random.Random(seed)
        self._cache = {}  # (cells, current_player) -> negamax vrijednost

    def select_action(self, state):
        best_value = None
        best_actions = []
        move_values = {}
        for action in state.legal_actions():
            child = state.clone()
            child.play(action)
            value = -self._negamax(child)
            move_values[action] = value
            if best_value is None or value > best_value:
                best_value = value
                best_actions = [action]
            elif value == best_value:
                best_actions.append(action)

        self.last_decision_info.update({
            "agent": self.name,
            "move_values": move_values,
            "best_value": best_value,
        })
        # Slučajan izbor među jednako dobrim potezima — partije protiv
        # Minimaxa nisu uvijek identične, što je bitno za eksperimente.
        return self.rng.choice(best_actions)

    def _negamax(self, state):
        """Egzaktna vrijednost stanja iz ugla igrača koji je na potezu."""
        key = (tuple(state.board.cells), state.current_player)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        if state.winner != EMPTY:
            # Prethodni igrač je upravo pobijedio => igrač na potezu je izgubio.
            # Veća dubina (kasniji kraj) -> manja kazna => odugovlači poraz.
            value = -(WIN_SCORE - state.move_count)
        elif state.move_count == NUM_CELLS:
            value = 0  # remi
        else:
            value = max(
                -self._negamax(state.apply_action(a))
                for a in state.legal_actions()
            )

        self._cache[key] = value
        return value
