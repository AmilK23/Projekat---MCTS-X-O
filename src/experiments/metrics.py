"""
metrics.py — Strukture podataka i metrike eksperimenata.

Metrike koje se prate po meču (skupu partija iste konfiguracije):
    win rate / draw rate / loss rate  — udio pobjeda/remija/poraza agenta 1,
    avg decision time                 — prosječno vrijeme odlučivanja PO POTEZU,
    avg game length                   — prosječan broj poteza po partiji.

Prosječno vrijeme se računa kao ukupno_vrijeme / ukupno_poteza (a ne kao
prosjek prosjeka po partijama), da kratke partije ne bi imale veću težinu.
"""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class GameRecord:
    """Sažetak jedne odigrane partije."""
    winner_agent: int        # 0 = remi, 1 = pobijedio agent1, 2 = pobijedio agent2
    n_moves: int             # ukupan broj odigranih poteza
    time_agent1: float       # ukupno vrijeme odlučivanja agenta 1 (sekunde)
    moves_agent1: int        # broj poteza agenta 1
    time_agent2: float
    moves_agent2: int


@dataclass
class MatchResult:
    """Agregat rezultata jednog meča (n_games partija iste konfiguracije)."""
    pairing: str             # npr. "mcts_vs_random"
    agent1: str
    agent2: str
    n_simulations: object = None   # broj MCTS simulacija (None ako nema MCTS-a)
    exploration_c: object = None
    n_games: int = 0
    wins_agent1: int = 0
    wins_agent2: int = 0
    draws: int = 0
    total_moves: int = 0
    total_time_agent1: float = 0.0
    total_moves_agent1: int = 0
    total_time_agent2: float = 0.0
    total_moves_agent2: int = 0
    records: list = field(default_factory=list, repr=False)

    def add(self, record: GameRecord):
        self.n_games += 1
        if record.winner_agent == 1:
            self.wins_agent1 += 1
        elif record.winner_agent == 2:
            self.wins_agent2 += 1
        else:
            self.draws += 1
        self.total_moves += record.n_moves
        self.total_time_agent1 += record.time_agent1
        self.total_moves_agent1 += record.moves_agent1
        self.total_time_agent2 += record.time_agent2
        self.total_moves_agent2 += record.moves_agent2
        self.records.append(record)

    # ---------- izvedene metrike ----------

    @property
    def win_rate_agent1(self):
        return self.wins_agent1 / self.n_games if self.n_games else 0.0

    @property
    def loss_rate_agent1(self):
        return self.wins_agent2 / self.n_games if self.n_games else 0.0

    @property
    def draw_rate(self):
        return self.draws / self.n_games if self.n_games else 0.0

    @property
    def avg_time_agent1(self):
        """Prosječno vrijeme odlučivanja agenta 1 po potezu (sekunde)."""
        return (self.total_time_agent1 / self.total_moves_agent1
                if self.total_moves_agent1 else 0.0)

    @property
    def avg_time_agent2(self):
        return (self.total_time_agent2 / self.total_moves_agent2
                if self.total_moves_agent2 else 0.0)

    @property
    def avg_game_length(self):
        return self.total_moves / self.n_games if self.n_games else 0.0

    def to_dict(self):
        """Ravan zapis za jedan red CSV tabele rezultata."""
        return {
            "pairing": self.pairing,
            "agent1": self.agent1,
            "agent2": self.agent2,
            "n_simulations": self.n_simulations,
            "exploration_c": self.exploration_c,
            "n_games": self.n_games,
            "wins_agent1": self.wins_agent1,
            "wins_agent2": self.wins_agent2,
            "draws": self.draws,
            "win_rate_agent1": round(self.win_rate_agent1, 4),
            "draw_rate": round(self.draw_rate, 4),
            "loss_rate_agent1": round(self.loss_rate_agent1, 4),
            "avg_time_agent1_ms": round(self.avg_time_agent1 * 1000, 3),
            "avg_time_agent2_ms": round(self.avg_time_agent2 * 1000, 3),
            "avg_game_length": round(self.avg_game_length, 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

    def summary_line(self):
        """Kratak ASCII sažetak za ispis u konzoli."""
        sims = f" sims={self.n_simulations}" if self.n_simulations else ""
        return (f"{self.agent1} vs {self.agent2}{sims}: "
                f"{self.wins_agent1}-{self.draws}-{self.wins_agent2} "
                f"(win {self.win_rate_agent1:.1%}, draw {self.draw_rate:.1%}, "
                f"loss {self.loss_rate_agent1:.1%})")
