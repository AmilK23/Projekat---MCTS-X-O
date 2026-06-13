"""
heuristic_mcts_agent.py — MCTS sa heurističkim rollout-om.

Razlika u odnosu na osnovni MCTS je samo u rollout politici. Umjesto
slučajnih poteza, simulacija prati prioritet:
  1. ako postoji potez koji odmah pobjeđuje — odigraj ga
  2. ako protivnik ima potez koji odmah pobjeđuje — blokiraj ga
  3. inače centar, pa uglovi, pa ivice (slučajan izbor unutar grupe)
  
Ideja: kvalitetniji rollout daje realniju procjenu vrijednosti stanja iz
MANJEG broja simulacija, jer slučajne simulacije često "previde" očigledne
pobjede i blokade. Cijena je skuplji pojedinačni rollout potez (provjera
pobjede/blokade za svaki slobodan potez), pa se isplativost mjeri
eksperimentalno poređenjem sa osnovnim MCTS-om.
"""

from ..game.board import EMPTY, CENTER, CORNERS, opponent
from ..game.rules import is_winning_move
from .mcts_agent import MCTSAgent, DEFAULT_EXPLORATION_C


class HeuristicMCTSAgent(MCTSAgent):
    def __init__(self, name="HeuristicMCTS", n_simulations=1000,
                 exploration_c=DEFAULT_EXPLORATION_C, seed=None):
        super().__init__(name=name, n_simulations=n_simulations,
                         exploration_c=exploration_c, seed=seed)

    def _rollout_policy(self, state):
        cells = state.board.cells
        actions = state.legal_actions()
        me = state.current_player
        opp = opponent(me)

        # 1) Trenutna pobjeda — odigraj je odmah
        for action in actions:
            if is_winning_move(cells, action, me):
                return action

        # 2) Blokada protivničke trenutne pobjede
        blocks = [a for a in actions if is_winning_move(cells, a, opp)]
        if blocks:
            return blocks[0] if len(blocks) == 1 else self.rng.choice(blocks)

        # 3) Poziciona preferencija: centar -> uglovi -> ivice
        if cells[CENTER] == EMPTY:
            return CENTER
        corners = [a for a in actions if a in CORNERS]
        if corners:
            return self.rng.choice(corners)
        return self.rng.choice(actions)  # preostale su samo ivice
