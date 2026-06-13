"""
rules.py — Pravila igre: pobjedničke linije i detekcija pobjednika.

Ključna optimizacija: nakon svakog poteza provjeravaju se SAMO linije koje
prolaze kroz odigranu ćeliju (najviše 4 linije), umjesto svih 8. Time je
provjera pobjede O(1) po potezu, što je bitno jer MCTS u jednoj odluci
odigra hiljade kompletnih simuliranih partija.
"""

from .board import EMPTY, NUM_CELLS

# Svih 8 pobjedničkih linija
WINNING_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # redovi
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # kolone
    (0, 4, 8), (2, 4, 6),              # dijagonale
)

# Za svaku ćeliju: linije koje prolaze kroz nju (precomputed, jednom pri importu)
LINES_THROUGH_CELL = {
    cell: tuple(line for line in WINNING_LINES if cell in line)
    for cell in range(NUM_CELLS)
}

# Za svaku ćeliju: parovi "partnerskih" ćelija po liniji. Ako obje partnerske
# ćelije drži isti igrač, potez u ovoj ćeliji odmah kompletira liniju.
LINE_PARTNERS = {
    cell: tuple(
        tuple(i for i in line if i != cell)
        for line in LINES_THROUGH_CELL[cell]
    )
    for cell in range(NUM_CELLS)
}


def move_wins(cells, cell, player):
    """Da li je potez igrača `player` u ćeliji `cell` upravo formirao liniju.

    Poziva se NAKON što je potez upisan u `cells`.
    """
    for a, b, c in LINES_THROUGH_CELL[cell]:
        if cells[a] == player and cells[b] == player and cells[c] == player:
            return True
    return False


def is_winning_move(cells, cell, player):
    """Da li bi potez u ćeliji `cell` ODMAH donio pobjedu igraču `player`.

    Provjera se radi PRIJE upisa i ne mijenja tablu — koristi je heuristički
    rollout (odigraj pobjednički potez / blokiraj protivnički).
    """
    for a, b in LINE_PARTNERS[cell]:
        if cells[a] == player and cells[b] == player:
            return True
    return False


def find_winner(cells):
    """Puna provjera svih 8 linija; vraća igrača-pobjednika ili EMPTY.

    Sporija varijanta — koristi se samo pri konstrukciji stanja iz
    proizvoljne table (testovi, analiza), ne u vrućoj petlji simulacija.
    """
    for a, b, c in WINNING_LINES:
        v = cells[a]
        if v != EMPTY and cells[b] == v and cells[c] == v:
            return v
    return EMPTY
