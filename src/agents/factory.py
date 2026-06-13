"""
factory.py — kreira agenta na osnovu imena (tokena).

Tokeni: "random", "minimax", "mcts", "hmcts".
"""

from .random_agent import RandomAgent
from .minimax_agent import MinimaxAgent
from .mcts_agent import MCTSAgent, DEFAULT_EXPLORATION_C
from .heuristic_mcts_agent import HeuristicMCTSAgent

AGENT_TOKENS = ("random", "minimax", "mcts", "hmcts")

DISPLAY_NAMES = {
    "random": "Random",
    "minimax": "Minimax",
    "mcts": "BasicMCTS",
    "hmcts": "HeuristicMCTS",
}

_MCTS_TOKENS = ("mcts", "hmcts")


def is_mcts_token(token):
    return token in _MCTS_TOKENS


def make_agent(token, n_simulations=1000, exploration_c=DEFAULT_EXPLORATION_C,
               seed=None):
    """Kreira novu instancu agenta za dati token."""
    if token == "random":
        return RandomAgent(name=DISPLAY_NAMES[token], seed=seed)
    if token == "minimax":
        return MinimaxAgent(name=DISPLAY_NAMES[token], seed=seed)
    if token == "mcts":
        return MCTSAgent(name=DISPLAY_NAMES[token], n_simulations=n_simulations,
                         exploration_c=exploration_c, seed=seed)
    if token == "hmcts":
        return HeuristicMCTSAgent(name=DISPLAY_NAMES[token],
                                  n_simulations=n_simulations,
                                  exploration_c=exploration_c, seed=seed)
    raise ValueError(f"Nepoznat tip agenta: {token!r} (očekivano: {AGENT_TOKENS})")
