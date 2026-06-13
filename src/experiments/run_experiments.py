"""
run_experiments.py — CLI za pokretanje kompletne eksperimentalne studije.

Pokretanje iz korijena projekta:

    python -m src.experiments.run_experiments
    python -m src.experiments.run_experiments --games 200 --sims 10 50 100 500 1000
    python -m src.experiments.run_experiments --pairings mcts_vs_minimax --sims 5000 --append

Rezultati se snimaju u results/experiment_results.csv, a grafikoni u
results/plots/. Opcija --append dopisuje nove redove u postojeći CSV
(korisno za naknadno dodavanje skupljih konfiguracija, npr. 5000 simulacija).
"""

import argparse
import os
import time

import pandas as pd

from ..agents.factory import make_agent, DISPLAY_NAMES
from ..agents.mcts_agent import DEFAULT_EXPLORATION_C
from ..utils.visualization import generate_all_plots
from .evaluator import play_match

# Standardni parovi studije: MCTS varijanta je uvijek agent1, pa se
# win_rate_agent1 u CSV-u uvijek odnosi na MCTS agenta od interesa.
PAIRINGS = {
    "mcts_vs_random": ("mcts", "random"),
    "hmcts_vs_random": ("hmcts", "random"),
    "mcts_vs_minimax": ("mcts", "minimax"),
    "hmcts_vs_minimax": ("hmcts", "minimax"),
    "mcts_vs_hmcts": ("mcts", "hmcts"),
}

DEFAULT_SIMS = [10, 50, 100, 500, 1000]
DEFAULT_RESULTS = os.path.join("results", "experiment_results.csv")
DEFAULT_PLOTS = os.path.join("results", "plots")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Eksperimentalno poredjenje agenata (MCTS, Minimax, Random).")
    parser.add_argument("--games", type=int, default=200,
                        help="broj partija po konfiguraciji (default: 200)")
    parser.add_argument("--sims", type=int, nargs="+", default=DEFAULT_SIMS,
                        help=f"brojevi MCTS simulacija (default: {DEFAULT_SIMS})")
    parser.add_argument("--c", type=float, default=DEFAULT_EXPLORATION_C,
                        help="eksploraciona konstanta C (default: sqrt(2))")
    parser.add_argument("--pairings", nargs="+", choices=list(PAIRINGS),
                        default=list(PAIRINGS),
                        help="koji se parovi agenata testiraju (default: svi)")
    parser.add_argument("--out", default=DEFAULT_RESULTS,
                        help="putanja CSV fajla sa rezultatima")
    parser.add_argument("--plots-dir", default=DEFAULT_PLOTS,
                        help="folder za PNG grafikone")
    parser.add_argument("--append", action="store_true",
                        help="dopisi rezultate u postojeci CSV umjesto prepisivanja")
    parser.add_argument("--no-plots", action="store_true",
                        help="ne generisi grafikone")
    parser.add_argument("--seed", type=int, default=42,
                        help="bazni seed za reproducibilnost (default: 42)")
    return parser.parse_args()


def run_suite(games, sims_list, exploration_c, pairings, base_seed):
    """Odigrava sve mečeve i vraća listu redova (dict) za CSV."""
    rows = []
    config_index = 0
    for pairing in pairings:
        token1, token2 = PAIRINGS[pairing]
        for sims in sims_list:
            config_index += 1
            # Svjezi, nezavisno seedovani agenti za svaku konfiguraciju
            agent1 = make_agent(token1, n_simulations=sims,
                                exploration_c=exploration_c,
                                seed=base_seed + 2 * config_index)
            agent2 = make_agent(token2, n_simulations=sims,
                                exploration_c=exploration_c,
                                seed=base_seed + 2 * config_index + 1)
            print(f"[{config_index}] {DISPLAY_NAMES[token1]} vs "
                  f"{DISPLAY_NAMES[token2]}, sims={sims}, games={games} ...",
                  flush=True)
            start = time.perf_counter()
            result = play_match(
                agent1, agent2, n_games=games, alternate_starts=True,
                pairing=pairing, n_simulations=sims,
                exploration_c=round(exploration_c, 4),
            )
            elapsed = time.perf_counter() - start
            print(f"    -> {result.summary_line()}  [{elapsed:.1f}s]", flush=True)
            rows.append(result.to_dict())
    return rows


def save_results(rows, out_path, append):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df_new = pd.DataFrame(rows)
    if append and os.path.exists(out_path):
        df_old = pd.read_csv(out_path)
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(out_path, index=False)
    return df_new


def main():
    args = parse_args()
    total_start = time.perf_counter()
    print(f"Pokrecem studiju: pairings={args.pairings}, sims={args.sims}, "
          f"games={args.games}, C={args.c:.3f}", flush=True)

    rows = run_suite(args.games, args.sims, args.c, args.pairings, args.seed)
    df = save_results(rows, args.out, args.append)
    print(f"Rezultati sacuvani u: {args.out} ({len(df)} redova ukupno)", flush=True)

    if not args.no_plots:
        saved = generate_all_plots(df, args.plots_dir)
        for path in saved:
            print(f"Grafikon sacuvan: {path}", flush=True)

    print(f"Gotovo za {time.perf_counter() - total_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
