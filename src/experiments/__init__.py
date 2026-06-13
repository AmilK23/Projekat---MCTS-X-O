"""Eksperimentalni modul: automatsko odigravanje partija i mjerenje metrika."""

from .metrics import GameRecord, MatchResult
from .evaluator import play_game, play_match

__all__ = ["GameRecord", "MatchResult", "play_game", "play_match"]
