"""
evaluator.py — Automatsko odigravanje partija između dva agenta.

Metodološke napomene:
- Jedna partija nije dovoljna za ocjenu algoritma: MCTS (i Random) su
  stohastički, pa se kvalitet ocjenjuje na VELIKOM broju partija, agregatnim
  metrikama (win/draw/loss rate) — vidi metrics.py.
- U Iks-Oksu prvi igrač (X) ima prednost. Da ta prednost ne bi iskrivila
  poređenje, agenti naizmjenično počinju (alternate_starts=True): agent1
  igra kao X u parnim, a kao O u neparnim partijama.
- Rezultati se vode PO AGENTU, ne po simbolu — winner_agent kaže koji je
  agent pobijedio, bez obzira na to da li je u toj partiji bio X ili O.
"""

from ..game.board import EMPTY, PLAYER_X, PLAYER_O
from ..game.game_state import TicTacToeState
from .metrics import GameRecord, MatchResult


def play_game(agent1, agent2, agent1_starts=True):
    """Odigrava jednu partiju i vraća GameRecord.

    Prvi igrač (X) je agent1 ako je agent1_starts, inače agent2.
    """
    state = TicTacToeState()
    agent1_symbol = PLAYER_X if agent1_starts else PLAYER_O
    agents = {
        agent1_symbol: agent1,
        (PLAYER_O if agent1_starts else PLAYER_X): agent2,
    }
    times = {PLAYER_X: [], PLAYER_O: []}

    while not state.is_terminal():
        player = state.current_player
        agent = agents[player]
        action = agent.choose(state)
        times[player].append(agent.last_decision_info["time_seconds"])
        state.play(action)

    if state.winner == EMPTY:
        winner_agent = 0
    else:
        winner_agent = 1 if state.winner == agent1_symbol else 2

    t1 = times[agent1_symbol]
    t2 = times[PLAYER_O if agent1_symbol == PLAYER_X else PLAYER_X]
    return GameRecord(
        winner_agent=winner_agent,
        n_moves=state.move_count,
        time_agent1=sum(t1), moves_agent1=len(t1),
        time_agent2=sum(t2), moves_agent2=len(t2),
    )


def play_match(agent1, agent2, n_games=100, alternate_starts=True,
               pairing=None, n_simulations=None, exploration_c=None,
               progress_callback=None):
    """Odigrava meč od n_games partija i vraća agregirani MatchResult.

    progress_callback(i, n) se poziva nakon svake partije — koristi ga
    Streamlit aplikacija za progress bar, a CLI za ispis napretka.
    """
    result = MatchResult(
        pairing=pairing or f"{agent1.name}_vs_{agent2.name}",
        agent1=agent1.name, agent2=agent2.name,
        n_simulations=n_simulations, exploration_c=exploration_c,
    )
    for game_index in range(n_games):
        agent1_starts = True if not alternate_starts else (game_index % 2 == 0)
        result.add(play_game(agent1, agent2, agent1_starts=agent1_starts))
        if progress_callback is not None:
            progress_callback(game_index + 1, n_games)
    return result
