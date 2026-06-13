"""
game_state.py — Apstraktno stanje igre + konkretna implementacija za Iks-Oks.

`GameState` definiše minimalni interfejs koji svi agenti (Random, Minimax,
MCTS) očekuju. Zahvaljujući tome agenti ne znaju ništa o Iks-Oksu: isti
MCTS kod bi bez izmjena radio i nad drugom igrom (npr. Connect Four) —
dovoljno je napisati novu podklasu `GameState`.
"""

from abc import ABC, abstractmethod

from .board import Board, EMPTY, PLAYER_X, NUM_CELLS, opponent
from . import rules


class GameState(ABC):
    """Interfejs stanja igre za dva igrača sa naizmjeničnim potezima.

    Očekivani atributi konkretnih implementacija:
        current_player — igrač koji je na potezu
        winner         — pobjednik (EMPTY dok ga nema / pri remiju)
    """

    __slots__ = ()

    @abstractmethod
    def legal_actions(self):
        """Lista legalnih poteza u trenutnom stanju."""

    @abstractmethod
    def play(self, action):
        """Odigrava potez i MUTIRA stanje (brza varijanta za simulacije)."""

    @abstractmethod
    def clone(self):
        """Nezavisna kopija stanja (za grananje u stablu pretrage)."""

    @abstractmethod
    def is_terminal(self):
        """Da li je partija završena (pobjeda ili remi)."""

    def apply_action(self, action):
        """Funkcionalna varijanta: vraća NOVO stanje, original ostaje netaknut."""
        new_state = self.clone()
        new_state.play(action)
        return new_state

    def result(self, player):
        """Ishod ZAVRŠENE partije iz ugla datog igrača.

        1.0 = pobjeda, 0.5 = remi, 0.0 = poraz. Remi vrijedi 0.5 (a ne 0)
        da MCTS kod igara poput Iks-Oksa, gdje je optimalan ishod remi,
        ne bi tretirao remi kao poraz.
        """
        if not self.is_terminal():
            raise ValueError("result() je definisan samo za terminalna stanja.")
        if self.winner == EMPTY:
            return 0.5
        return 1.0 if self.winner == player else 0.0


class TicTacToeState(GameState):
    """Kompletno stanje partije Iks-Oksa: tabla + igrač na potezu + ishod."""

    __slots__ = ("board", "current_player", "winner", "move_count", "last_action")

    def __init__(self, board=None, current_player=PLAYER_X):
        if board is None:
            self.board = Board()
            self.winner = EMPTY
        else:
            # Stanje konstruisano iz "sredine partije" (testovi, analiza)
            self.board = board
            self.winner = rules.find_winner(board.cells)
        self.current_player = current_player
        self.move_count = NUM_CELLS - self.board.cells.count(EMPTY)
        self.last_action = None

    def legal_actions(self):
        if self.winner != EMPTY:
            return []
        return self.board.legal_moves()

    def play(self, action):
        board = self.board
        board.place(action, self.current_player)
        # Inkrementalna O(1) provjera: samo linije kroz odigranu ćeliju
        if rules.move_wins(board.cells, action, self.current_player):
            self.winner = self.current_player
        self.move_count += 1
        self.last_action = action
        self.current_player = opponent(self.current_player)

    def clone(self):
        # Zaobilazi __init__ (i find_winner) — kloniranje je vruća putanja MCTS-a
        new = TicTacToeState.__new__(TicTacToeState)
        new.board = self.board.copy()
        new.current_player = self.current_player
        new.winner = self.winner
        new.move_count = self.move_count
        new.last_action = self.last_action
        return new

    def is_terminal(self):
        return self.winner != EMPTY or self.move_count == NUM_CELLS

    def __str__(self):
        return str(self.board)
