"""
test_core.py — Validacija logike igre i agenata.

Pokretanje iz korijena projekta (bez dodatnih biblioteka):
    python -m tests.test_core
Ili preko pytest-a (ako je instaliran):
    pytest tests/
"""

from src.game.board import Board, EMPTY, PLAYER_X, PLAYER_O, CENTER
from src.game.game_state import TicTacToeState
from src.agents.random_agent import RandomAgent
from src.agents.minimax_agent import MinimaxAgent
from src.agents.mcts_agent import MCTSAgent
from src.agents.heuristic_mcts_agent import HeuristicMCTSAgent
from src.experiments.evaluator import play_match


def _state_from(x_cells, o_cells, to_move):
    """Pomoćna funkcija: konstruiše stanje iz zadatih pozicija figura."""
    board = Board()
    for c in x_cells:
        board.cells[c] = PLAYER_X
    for c in o_cells:
        board.cells[c] = PLAYER_O
    return TicTacToeState(board=board, current_player=to_move)


def test_win_detection():
    # Pobjeda u redu
    state = TicTacToeState()
    for move in (0, 3, 1, 4, 2):           # X: 0,1,2 (prvi red)
        state.play(move)
    assert state.is_terminal() and state.winner == PLAYER_X
    assert state.legal_actions() == []      # nakon pobjede nema legalnih poteza

    # Pobjeda u koloni (O)
    state = TicTacToeState()
    for move in (0, 2, 1, 5, 4, 8):         # O: 2,5,8 (treca kolona)
        state.play(move)
    assert state.winner == PLAYER_O

    # Pobjeda na dijagonali
    state = TicTacToeState()
    for move in (0, 1, 4, 2, 8):            # X: 0,4,8
        state.play(move)
    assert state.winner == PLAYER_X


def test_draw_detection():
    # Poznata remi-partija: X={0,2,5,6,7}, O={1,3,4,8}
    state = TicTacToeState()
    for move in (0, 1, 2, 3, 5, 4, 6, 8, 7):
        assert not state.is_terminal()
        state.play(move)
    assert state.is_terminal() and state.winner == EMPTY
    assert state.result(PLAYER_X) == 0.5 and state.result(PLAYER_O) == 0.5


def test_clone_independence():
    state = TicTacToeState()
    state.play(4)
    clone = state.clone()
    clone.play(0)
    assert state.board.cells[0] == EMPTY      # original netaknut
    assert state.current_player == PLAYER_O
    assert clone.current_player == PLAYER_X


def test_minimax_never_loses():
    minimax = MinimaxAgent(seed=7)
    random_agent = RandomAgent(seed=13)
    result = play_match(minimax, random_agent, n_games=100, alternate_starts=True)
    assert result.wins_agent2 == 0, "Random je pobijedio Minimax — greska u Minimaxu!"


def test_minimax_self_play_is_draw():
    result = play_match(MinimaxAgent(seed=1), MinimaxAgent(seed=2),
                        n_games=20, alternate_starts=True)
    assert result.draws == 20, "Optimalna igra obje strane mora biti remi!"


def test_mcts_plays_legal_and_beats_random():
    # Legalnost je garantovana konstrukcijom (Board.place baca izuzetak),
    # pa je dovoljno da mec prodje bez izuzetka; uz to MCTS mora ubjedljivo
    # da pobjedjuje Random agenta.
    mcts = MCTSAgent(n_simulations=200, seed=3)
    result = play_match(mcts, RandomAgent(seed=4), n_games=40, alternate_starts=True)
    assert result.win_rate_agent1 >= 0.6, (
        f"MCTS (200 sims) pobjedjuje Random u samo {result.win_rate_agent1:.0%}")


def test_heuristic_rollout_priorities():
    agent = HeuristicMCTSAgent(n_simulations=10, seed=5)

    # 1) Pobjednicki potez ima prioritet (cak i kad prijeti protivnik):
    #    X drzi 0,1 -> pobjeda na 2; O drzi 4,5 -> prijetnja na 3.
    state = _state_from(x_cells=(0, 1), o_cells=(4, 5), to_move=PLAYER_X)
    assert agent._rollout_policy(state) == 2

    # 2) Blokada protivnicke pobjede: O drzi 0,1 -> X mora na 2.
    state = _state_from(x_cells=(4,), o_cells=(0, 1), to_move=PLAYER_X)
    assert agent._rollout_policy(state) == 2

    # 3) Bez prijetnji: preferira centar.
    state = TicTacToeState()
    assert agent._rollout_policy(state) == CENTER


def test_mcts_blocks_immediate_threat():
    # O drzi 0,1 i prijeti pobjedom na 2 — MCTS sa dovoljno simulacija
    # mora da blokira (jedini potez koji ne gubi odmah).
    state = _state_from(x_cells=(4, 8), o_cells=(0, 1), to_move=PLAYER_X)
    agent = MCTSAgent(n_simulations=1000, seed=11)
    assert agent.choose(state) == 2


ALL_TESTS = [
    test_win_detection,
    test_draw_detection,
    test_clone_independence,
    test_minimax_never_loses,
    test_minimax_self_play_is_draw,
    test_mcts_plays_legal_and_beats_random,
    test_heuristic_rollout_priorities,
    test_mcts_blocks_immediate_threat,
]


if __name__ == "__main__":
    for test in ALL_TESTS:
        test()
        print(f"OK  {test.__name__}")
    print("\nSVI TESTOVI PROSLI.")
