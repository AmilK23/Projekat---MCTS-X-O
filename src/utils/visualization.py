"""
visualization.py  Grafikoni rezultata eksperimenata (matplotlib).

Svaka plot funkcija prima DataFrame sa rezultatima (format kao u
results/experiment_results.csv) i vraća matplotlib Figure (ili None ako u
podacima nema odgovarajućeg para agenata). Isti kod koriste:
    - CLI eksperimenti  -> snimanje PNG fajlova u results/plots/
    - Streamlit         -> prikaz grafikona uživo (st.pyplot)

Ako CSV sadrži više redova za istu konfiguraciju (pairing, n_simulations) 
npr. dopisivani eksperimenti, redovi se agregiraju sabiranjem brojača
(partije, pobjede, remiji), pa se procenti računaju iz ukupnih suma.
"""

import os

import matplotlib
matplotlib.use("Agg")  # bez GUI backenda: radi i u CLI i u Streamlitu
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

# Vizuelni stil usklađen sa paletom aplikacije (bakarna + čelično-plava,
# topla tinta, tihe ivice) — čitljivo i na projektoru.
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBC2BA",
    "axes.labelcolor": "#2B2522",
    "text.color": "#2B2522",
    "xtick.color": "#6F6862",
    "ytick.color": "#6F6862",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#2B2522",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#2B2522",
    "legend.frameon": False,
    "font.size": 10.5,
})

PAIRING_LABELS = {
    "mcts_vs_random": "Basic MCTS vs Random",
    "hmcts_vs_random": "Heuristic MCTS vs Random",
    "mcts_vs_minimax": "Basic MCTS vs Minimax",
    "hmcts_vs_minimax": "Heuristic MCTS vs Minimax",
    "mcts_vs_hmcts": "Basic MCTS vs Heuristic MCTS",
}

COLOR_BASIC = "#35608A"      # čelično-plava: Basic MCTS
COLOR_HEURISTIC = "#C2551C"  # bakarna: Heuristic MCTS
COLOR_DRAW = "#8A8178"       # topli neutral: remiji


def _aggregate(df):
    """Sabira duple redove iste konfiguracije i ponovo računa procente."""
    df = df.dropna(subset=["n_simulations"]).copy()
    if df.empty:
        return df
    grouped = df.groupby(["pairing", "n_simulations"], as_index=False).agg(
        n_games=("n_games", "sum"),
        wins_agent1=("wins_agent1", "sum"),
        wins_agent2=("wins_agent2", "sum"),
        draws=("draws", "sum"),
        avg_time_agent1_ms=("avg_time_agent1_ms", "mean"),
        avg_time_agent2_ms=("avg_time_agent2_ms", "mean"),
        avg_game_length=("avg_game_length", "mean"),
    )
    grouped["win_rate_agent1"] = grouped["wins_agent1"] / grouped["n_games"]
    grouped["draw_rate"] = grouped["draws"] / grouped["n_games"]
    grouped["loss_rate_agent1"] = grouped["wins_agent2"] / grouped["n_games"]
    return grouped.sort_values("n_simulations")


def _pairing_data(df, pairing):
    agg = _aggregate(df)
    if agg.empty:
        return agg
    return agg[agg["pairing"] == pairing]


def _style_log_x(ax, sims):
    ax.set_xscale("log")
    ax.set_xticks(sorted(sims))
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.grid(True, alpha=0.12)


def plot_win_rate_vs_simulations(df):
    """Uspješnost MCTS varijanti protiv Random agenta po broju simulacija."""
    pairs = [("mcts_vs_random", COLOR_BASIC), ("hmcts_vs_random", COLOR_HEURISTIC)]
    series = [(p, c, _pairing_data(df, p)) for p, c in pairs]
    series = [(p, c, s) for p, c, s in series if not s.empty]
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    all_sims = set()
    for pairing, color, sub in series:
        all_sims.update(sub["n_simulations"])
        ax.plot(sub["n_simulations"], sub["win_rate_agent1"] * 100,
                marker="o", color=color,
                label=f"{PAIRING_LABELS[pairing]} — pobjede")
        ax.plot(sub["n_simulations"], sub["draw_rate"] * 100,
                marker="s", linestyle="--", color=color, alpha=0.5,
                label=f"{PAIRING_LABELS[pairing]} — remiji")
    _style_log_x(ax, all_sims)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Broj MCTS simulacija po potezu")
    ax.set_ylabel("Procenat partija (%)")
    ax.set_title("Uspješnost MCTS agenata protiv Random agenta")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_minimax_convergence(df):
    """Približavanje optimalnoj strategiji: remiji i porazi protiv Minimaxa.

    Minimax igra optimalno, pa MCTS ne može pobijediti, što je remija više,
    a poraza manje, MCTS je bliži optimalnoj strategiji.
    """
    pairs = [("mcts_vs_minimax", COLOR_BASIC), ("hmcts_vs_minimax", COLOR_HEURISTIC)]
    series = [(p, c, _pairing_data(df, p)) for p, c in pairs]
    series = [(p, c, s) for p, c, s in series if not s.empty]
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    all_sims = set()
    for pairing, color, sub in series:
        all_sims.update(sub["n_simulations"])
        label = PAIRING_LABELS[pairing].replace(" vs Minimax", "")
        ax.plot(sub["n_simulations"], sub["draw_rate"] * 100,
                marker="o", color=color, label=f"{label} — remiji (cilj: 100%)")
        ax.plot(sub["n_simulations"], sub["loss_rate_agent1"] * 100,
                marker="x", linestyle="--", color=color, alpha=0.6,
                label=f"{label} — porazi (cilj: 0%)")
    _style_log_x(ax, all_sims)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Broj MCTS simulacija po potezu")
    ax.set_ylabel("Procenat partija (%)")
    ax.set_title("Konvergencija MCTS-a ka optimalnoj (Minimax) strategiji")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_decision_time(df):
    """Prosječno vrijeme odlučivanja po potezu u zavisnosti od broja simulacija."""
    pairs = [("mcts_vs_random", COLOR_BASIC, "Basic MCTS"),
             ("hmcts_vs_random", COLOR_HEURISTIC, "Heuristic MCTS")]
    series = [(c, lbl, _pairing_data(df, p)) for p, c, lbl in pairs]
    series = [(c, lbl, s) for c, lbl, s in series if not s.empty]
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    all_sims = set()
    for color, label, sub in series:
        all_sims.update(sub["n_simulations"])
        ax.plot(sub["n_simulations"], sub["avg_time_agent1_ms"],
                marker="o", color=color, label=label)
    _style_log_x(ax, all_sims)
    ax.set_yscale("log")
    ax.set_xlabel("Broj MCTS simulacija po potezu")
    ax.set_ylabel("Prosječno vrijeme odlučivanja po potezu (ms)")
    ax.set_title("Cijena odluke: vrijeme raste linearno sa brojem simulacija")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_basic_vs_heuristic(df):
    """Direktan duel Basic MCTS protiv Heuristic MCTS (naslagani procenti)."""
    sub = _pairing_data(df, "mcts_vs_hmcts")
    if sub.empty:
        return None

    sims = sub["n_simulations"].astype(int).tolist()
    x = np.arange(len(sims))
    wins1 = (sub["win_rate_agent1"] * 100).to_numpy()
    draws = (sub["draw_rate"] * 100).to_numpy()
    wins2 = (sub["loss_rate_agent1"] * 100).to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, wins1, color=COLOR_BASIC, label="Basic MCTS pobjede")
    ax.bar(x, draws, bottom=wins1, color=COLOR_DRAW, alpha=0.6, label="Remiji")
    ax.bar(x, wins2, bottom=wins1 + draws, color=COLOR_HEURISTIC,
           label="Heuristic MCTS pobjede")
    ax.set_xticks(x)
    ax.set_xticklabels(sims)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Broj simulacija po potezu (oba agenta)")
    ax.set_ylabel("Procenat partija (%)")
    ax.set_title("Direktan duel: Basic MCTS protiv Heuristic MCTS")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


ALL_PLOTS = {
    "win_rate_vs_simulations.png": plot_win_rate_vs_simulations,
    "minimax_convergence.png": plot_minimax_convergence,
    "decision_time.png": plot_decision_time,
    "basic_vs_heuristic.png": plot_basic_vs_heuristic,
}


def generate_all_plots(df, out_dir):
    """Snima sve grafikone (za koje postoje podaci) u out_dir; vraća putanje."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for filename, plot_func in ALL_PLOTS.items():
        fig = plot_func(df)
        if fig is None:
            continue
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)
    return saved
