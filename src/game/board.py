"""
board.py — Reprezentacija table za igru Iks-Oks (Tic-Tac-Toe).

Tabla je lista od 9 ćelija, indeksiranih 0..8:

    0 | 1 | 2
   ---+---+---
    3 | 4 | 5
   ---+---+---
    6 | 7 | 8

Ćelije su cijeli brojevi (a ne stringovi) radi brzine: MCTS u toku jedne
odluke izvrši i po nekoliko hiljada simuliranih partija, pa kopiranje i
poređenje ćelija mora biti što jeftinije.
"""

# Vrijednosti ćelija
EMPTY = 0
PLAYER_X = 1
PLAYER_O = 2

BOARD_SIZE = 3
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

# Simboli za prikaz (UI, ispis u konzoli)
SYMBOLS = {EMPTY: " ", PLAYER_X: "X", PLAYER_O: "O"}

# Strateške grupe polja — koristi ih heuristički rollout
CENTER = 4
CORNERS = (0, 2, 6, 8)
EDGES = (1, 3, 5, 7)


def opponent(player):
    """Vraća protivnika datog igrača (X <-> O)."""
    return PLAYER_X + PLAYER_O - player


def cell_to_coords(cell):
    """Pretvara indeks ćelije (0..8) u koordinate (red, kolona), 0-bazirano."""
    return divmod(cell, BOARD_SIZE)


class Board:
    """Minimalna i brza reprezentacija table 3x3."""

    __slots__ = ("cells",)

    def __init__(self, cells=None):
        self.cells = list(cells) if cells is not None else [EMPTY] * NUM_CELLS

    def legal_moves(self):
        """Lista indeksa svih praznih ćelija."""
        cells = self.cells
        return [i for i in range(NUM_CELLS) if cells[i] == EMPTY]

    def place(self, cell, player):
        """Upisuje potez; dvostruko popunjavanje ćelije je greška u logici."""
        if self.cells[cell] != EMPTY:
            raise ValueError(f"Ćelija {cell} je već zauzeta.")
        self.cells[cell] = player

    def is_full(self):
        return EMPTY not in self.cells

    def copy(self):
        return Board(self.cells)

    def __str__(self):
        rows = []
        for r in range(BOARD_SIZE):
            row = self.cells[r * BOARD_SIZE:(r + 1) * BOARD_SIZE]
            rows.append(" " + " | ".join(SYMBOLS[v] for v in row))
        return "\n---+---+---\n".join(rows)
