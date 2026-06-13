"""
app.py — Streamlit aplikacija: Monte Carlo Tree Search na primjeru Iks-Oksa.

Pokretanje iz korijena projekta:
    streamlit run app.py

Sekcije aplikacije:
    1. Uvod                  — tema i cilj projekta
    2. Igraj protiv AI-ja    — interaktivna tabla 3x3
    3. Analiza MCTS odluke   — statistika poteza iz korijena stabla pretrage
    4. Eksperimenti          — automatski mečevi između agenata
    5. Grafikoni             — vizualizacija rezultata iz CSV-a
    6. Objašnjenje algoritma — kratak vodič kroz MCTS i UCT
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.game.board import (EMPTY, PLAYER_X, PLAYER_O, SYMBOLS, BOARD_SIZE,
                            opponent, cell_to_coords)
from src.game.game_state import TicTacToeState
from src.game.rules import WINNING_LINES
from src.agents.factory import make_agent, is_mcts_token
from src.experiments.evaluator import play_match
from src.utils import visualization as viz

RESULTS_CSV = os.path.join("results", "experiment_results.csv")
PLOTS_DIR = os.path.join("results", "plots")

# Prikazno ime interni token agenta (src/agents/factory.py)
AGENT_CHOICES = {
    "Random": "random",
    "Minimax (optimalan)": "minimax",
    "Basic MCTS": "mcts",
    "Heuristic MCTS": "hmcts",
}
SIM_CHOICES = [10, 50, 100, 500, 1000, 5000]

st.set_page_config(page_title="MCTS — Iks-Oks",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------
# Vizuelni identitet paleta


INK = "#3D332E"        # tijelo teksta
MUTED = "#7A6F68"       # sekundarni tekst
PRIMARY = "#C2551C"     # bakarna — akcije, X, naglasci
ACCENT = "#3D5A80"      # čelično-plava — O, drugi glas
SURFACE = "#FAF7F4"     # kartice
BORDER = "#E4DDD6"      # ivice

GLOBAL_CSS = f"""
<style>
/* glavni sadržaj: ograničena širina */
div[data-testid="stMainBlockContainer"], .block-container {{
  max-width: 1160px;
}}

/* tipografija */
h1, h2, h3 {{ letter-spacing: -0.02em; }}
h1 {{ font-weight: 800; }}
.stMarkdown p, .stMarkdown li {{ max-width: 75ch; }}
.hero-lead {{ font-size: 1.12rem; line-height: 1.65; max-width: 70ch;
              color: {INK}; }}

/* metrika kartice */
div[data-testid="stMetric"] {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 12px;
  padding: 0.65rem 1rem;
}}
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
  font-size: 0.82rem; color: {MUTED};
}}
div[data-testid="stMetricValue"] {{ font-size: 1.4rem; font-weight: 700; }}

/* dugmad */
.stButton button, .stFormSubmitButton button, .stDownloadButton button {{
  border-radius: 10px; font-weight: 600;
}}

/* sidebar navigacija: hover stanje */
section[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: 1rem; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  border-radius: 8px; padding: 4px 8px; width: 100%;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
  background: {SURFACE};
}}

/* skor  */
.score-row {{ display: flex; gap: 8px; margin: 10px 0 4px; flex-wrap: wrap; }}
.pill {{
  border: 1px solid {BORDER}; border-radius: 999px;
  background: {SURFACE}; color: {INK};
  padding: 3px 14px; font-size: 0.9rem;
}}
.pill b {{ font-size: 1rem; }}
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Pomoćne funkcije


def get_cached_agent(token, sims, c):
    """Vraća keširanog agenta za datu konfiguraciju (Minimax tako čuva
    transpozicionu tabelu između poteza i partija)."""
    cache = st.session_state.setdefault("agent_cache", {})
    key = (token, sims, round(c, 3))
    if key not in cache:
        cache[key] = make_agent(token, n_simulations=sims, exploration_c=c)
    return cache[key]


def start_new_game(human_symbol):
    st.session_state.game_state = TicTacToeState()
    st.session_state.human_symbol = human_symbol
    st.session_state.last_ai_decision = None
    st.session_state.result_recorded = False


def cell_label(value):
    return SYMBOLS[value] if value != EMPTY else "·"


def position_label(cell):
    row, col = cell_to_coords(cell)
    return f"({row + 1}, {col + 1})"


def winning_line(cells):
    """Vraća pobjedničku liniju (tri indeksa) ako postoji, inače None."""
    for a, b, c in WINNING_LINES:
        if cells[a] != EMPTY and cells[a] == cells[b] == cells[c]:
            return (a, b, c)
    return None


# Boje simbola na tabli (iz palete: X bakarni, O čelično-plavi)
X_COLOR = PRIMARY
O_COLOR = ACCENT
X_TINT = "#FBEAE0"    # pozadina pobjedničke linije X
O_TINT = "#E6ECF3"    # pozadina pobjedničke linije O


def board_css(cells, win_line=None, last_ai_cell=None, pop_cell=None):
    """Stil table: velika polja, hover, boje simbola, pobjednička linija.

    Streamlit >= 1.39 dodaje CSS klasu st-key-<key> oko elemenata sa ključem,
    pa se polja stilizuju pojedinačno preko ključeva cell_0..cell_8.
    """
    rules = [f"""
div[class*="st-key-cell_"] button {{
  width: 100%; max-width: 150px;
  aspect-ratio: 1 / 1; height: auto !important; min-height: 0 !important;
  display: block; margin: 0 auto; padding: 0;
  font-size: 46px !important; font-weight: 800; line-height: 1;
  border-radius: 14px;
  border: 2px solid {BORDER};
  background: #FFFFFF;
  color: #BDB3AC;
}}
div[class*="st-key-cell_"] button:not(:disabled):hover {{
  border-color: {PRIMARY};
  background: {SURFACE};
}}
div[class*="st-key-cell_"] button:disabled {{ cursor: default; }}
"""]
    for i, v in enumerate(cells):
        if v == EMPTY:
            continue
        color = X_COLOR if v == PLAYER_X else O_COLOR
        if win_line and i in win_line:
            # pobjednička linija: tonirana pozadina
            tint = X_TINT if v == PLAYER_X else O_TINT
            extra = f"background: {tint}; border-color: {color};"
        else:
            extra = ""
            if i == last_ai_cell:
                # posljednji AI potez: diskretno označen ivicom
                extra = f"border-color: {color};"
        rules.append(f'.st-key-cell_{i} button:disabled '
                     f'{{color: {color} !important; opacity: 1; {extra}}}')
    return "<style>" + "\n".join(rules) + "</style>"


# ----------------------------------------------------------------------
# Sekcija 1: Uvod

def section_intro():
    st.title("Monte Carlo Tree Search na primjeru igre Iks-Oks")
    st.markdown(
        '<p class="hero-lead"><strong>Tema projekta:</strong> '
        '<em>Implementacija naprednog algoritma za pronalaženje optimalnih '
        'strategija u složenim igrama (Monte Carlo Tree Search — MCTS).</em></p>',
        unsafe_allow_html=True)
    st.markdown("""
#### O čemu se radi?

U igrama sa naizmjeničnim potezima broj mogućih nastavaka partije raste
eksplozivno, pa se postavlja pitanje: **kako računar bira dobar potez?**
MCTS na to odgovara *statistički* — umjesto da pretraži sve mogućnosti,
on **simulira** veliki broj nasumičnih nastavaka partije i postepeno gradi
stablo pretrage, ulažući više simulacija u poteze koji izgledaju obećavajuće.

Iks-Oks je ovdje namjerno izabran kao **malo i kontrolisano okruženje**:
dovoljno jednostavno da se svaki dio algoritma može provjeriti (postoji čak i
optimalan protivnik — Minimax), a opet dovoljno bogato da se vide sve četiri
faze MCTS-a na djelu. Isti algoritam, bez izmjena u kodu agenta, radi i na
mnogo složenijim igrama (Connect Four, Go, Othello...) — upravo MCTS je srce
sistema AlphaGo, koji je 2016. pobijedio svjetskog prvaka u Gou.

#### Šta aplikacija nudi?

| Sekcija | Sadržaj |
|---|---|
| Igraj protiv AI-ja | partija protiv Random / Minimax / MCTS agenata |
| Analiza MCTS odluke | zašto je MCTS izabrao baš taj potez (posjete, win rate, UCT) |
| Eksperimenti | automatski mečevi: stotine partija između agenata |
| Grafikoni | uspješnost i vrijeme odlučivanja po broju simulacija |
| Objašnjenje algoritma | četiri faze MCTS-a i UCT formula |

#### Agenti u projektu

- **Random** — slučajni potezi (osnovni baseline),
- **Minimax** — egzaktno optimalna strategija,
- **Basic MCTS** — klasični MCTS sa slučajnim simulacijama,
- **Heuristic MCTS** — MCTS čije simulacije koriste jednostavno znanje o igri
  (odigraj pobjedu, blokiraj poraz, preferiraj centar).
""")
    st.info("Počni od sekcije **Igraj protiv AI-ja** — odigraj partiju protiv "
            "Basic MCTS agenta sa 10 simulacija, pa sa 1000, i uporedi koliko "
            "pametnije igra. Zatim u **Analizi** pogledaj zašto.")


# ----------------------------------------------------------------------
# Sekcija 2: Igraj protiv AI-ja

def section_play():
    st.header("Igraj protiv AI-ja")

    # --- podešavanja u sidebaru ---
    sb = st.sidebar
    sb.subheader("Podešavanja igre")
    agent_display = sb.selectbox("Protivnik (AI)", list(AGENT_CHOICES),
                                 index=2, key="opp_kind")
    token = AGENT_CHOICES[agent_display]
    human_choice = sb.radio("Tvoj simbol", ["X — igraš prvi", "O — igraš drugi"],
                            key="human_symbol_choice")
    chosen_symbol = PLAYER_X if human_choice.startswith("X") else PLAYER_O

    if is_mcts_token(token):
        sims = sb.select_slider("Broj MCTS simulacija po potezu",
                                SIM_CHOICES, value=500, key="play_sims")
        c_value = sb.slider("Eksploraciona konstanta C", 0.0, 3.0, 1.41, 0.01,
                            key="play_c")
    else:
        sims, c_value = 0, 0.0

    if sb.button("Nova igra", type="primary"):
        start_new_game(chosen_symbol)
        st.rerun()
    sb.caption("Promjena simbola važi od sljedeće **Nove igre**; protivnik, "
               "broj simulacija i C važe odmah.")

    if "game_state" not in st.session_state:
        start_new_game(chosen_symbol)

    gs = st.session_state.game_state
    human = st.session_state.human_symbol
    ai_player = opponent(human)
    agent = get_cached_agent(token, sims, c_value)

    # --- AI na potezu: izračunaj potez pa osvježi prikaz ---
    if not gs.is_terminal() and gs.current_player == ai_player:
        with st.spinner(f"{agent_display} razmišlja..."):
            action = agent.choose(gs)
        gs.play(action)
        st.session_state.last_ai_decision = {
            "display": agent_display,
            "action": action,
            "info": dict(agent.last_decision_info),
        }
        st.rerun()

    # --- centralna kolona: status, tabla, ishod ---
    decision = st.session_state.get("last_ai_decision")
    win_line = winning_line(gs.board.cells) if gs.is_terminal() else None
    last_ai_cell = decision["action"] if (decision and win_line is None) else None
    st.markdown(board_css(gs.board.cells, win_line, last_ai_cell,
                          pop_cell=gs.last_action),
                unsafe_allow_html=True)

    left, mid, right = st.columns([1, 2, 1])
    with mid:
        # statusna traka
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Ti igraš", SYMBOLS[human])
        col2.metric("Na potezu",
                    "—" if gs.is_terminal() else SYMBOLS[gs.current_player])
        if decision:
            info = decision["info"]
            col3.metric("AI potez · ms",
                        f"{position_label(decision['action'])} · "
                        f"{info['time_seconds'] * 1000:.0f}")
            col4.metric("AI simulacije", f"{info.get('simulations', '—')}")
        st.write("")

        # tabla 3x3
        for row in range(BOARD_SIZE):
            cols = st.columns(BOARD_SIZE, gap="small")
            for col in range(BOARD_SIZE):
                i = row * BOARD_SIZE + col
                value = gs.board.cells[i]
                disabled = (value != EMPTY or gs.is_terminal()
                            or gs.current_player != human)
                if cols[col].button(cell_label(value), key=f"cell_{i}",
                                    disabled=disabled):
                    gs.play(i)
                    st.rerun()

        # ishod i skor
        if gs.is_terminal():
            if not st.session_state.get("result_recorded"):
                score = st.session_state.setdefault(
                    "scoreboard", {"human": 0, "ai": 0, "draw": 0})
                if gs.winner == EMPTY:
                    score["draw"] += 1
                elif gs.winner == human:
                    score["human"] += 1
                else:
                    score["ai"] += 1
                st.session_state.result_recorded = True

            if gs.winner == EMPTY:
                st.info("**Neriješeno!** (Uz optimalnu igru obje strane, "
                        "Iks-Oks se uvijek završava remijem.)")
            elif gs.winner == human:
                st.success("**Pobijedio si!** Probaj isto protiv Minimaxa "
                           "ili MCTS-a sa više simulacija...")
            else:
                st.error(f"**{agent_display} je pobijedio.** "
                         "Klikni **Nova igra** u sidebaru za revanš.")

        score = st.session_state.get("scoreboard")
        if score:
            st.markdown(
                '<div class="score-row">'
                f'<span class="pill">Ti <b>{score["human"]}</b></span>'
                f'<span class="pill">AI <b>{score["ai"]}</b></span>'
                f'<span class="pill">Neriješeno <b>{score["draw"]}</b></span>'
                '</div>', unsafe_allow_html=True)

        if decision and "move_stats" in decision["info"]:
            st.caption("Detaljna statistika posljednje MCTS odluke je u "
                       "sekciji **Analiza MCTS odluke**.")


# ----------------------------------------------------------------------
# Sekcija 3: Analiza MCTS odluke

def section_analysis():
    st.header("Analiza MCTS odluke")
    st.markdown("""
MCTS **ne bira potez nasumično** za svaki legalan potez vodi statistiku:
koliko puta je istražen (*posjete*), koliko su simulacija iz njega završile
povoljno (*pobjede*; remi se računa 0.5) i kolika mu je UCT vrijednost.
Konačni potez je onaj sa **najviše posjeta** (tzv. *robust child*) algoritam
najviše simulacija ulaže upravo u najperspektivnije poteze.
""")
    decision = st.session_state.get("last_ai_decision")
    if not decision or "move_stats" not in decision.get("info", {}):
        st.info("Još nema MCTS odluke za analizu. Odigraj partiju protiv "
                "**Basic MCTS** ili **Heuristic MCTS** agenta u sekciji "
                "*Igraj protiv AI-ja*, pa se vrati ovdje.")
        return

    info = decision["info"]
    st.markdown(
        f"**Agent:** {info['agent']} &nbsp;·&nbsp; "
        f"**Simulacija:** {info['simulations']} &nbsp;·&nbsp; "
        f"**C:** {info['exploration_c']:.2f} &nbsp;·&nbsp; "
        f"**Vrijeme odluke:** {info['time_seconds'] * 1000:.1f} ms &nbsp;·&nbsp; "
        f"**Izabrani potez:** {position_label(info['chosen_action'])}")

    df = pd.DataFrame(info["move_stats"])
    table = pd.DataFrame({
        "Potez (red, kolona)": df["action"].map(position_label),
        "Posjete": df["visits"],
        "Pobjede (remi=0.5)": df["wins"],
        "Win rate %": (df["win_rate"] * 100).round(1),
        "UCT": df["uct"].round(3),
        "Izabran": df["chosen"].map({True: "Da", False: ""}),
    })
    st.dataframe(table, hide_index=True, use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)
    labels = df["action"].map(position_label)
    # izabrani potez bakarni (primarna boja), ostali tihi neutral
    colors = [PRIMARY if ch else "#CBC2BA" for ch in df["chosen"]]
    with chart_col1:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar(labels, df["visits"], color=colors)
        ax.set_ylabel("Broj posjeta")
        ax.set_title("Posjete po potezu (bakarno = izabran)")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with chart_col2:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar(labels, df["win_rate"] * 100, color=colors)
        ax.set_ylabel("Win rate (%)")
        ax.set_ylim(0, 100)
        ax.set_title("Procijenjeni win rate po potezu")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("""
**Kako čitati tabelu?** Potez sa najviše posjeta je statistički najpouzdanije
procijenjen — UCT selekcija je u njega ulagala najviše simulacija jer se
stalno iznova pokazivao kao najbolji. Visok win rate uz **malo** posjeta nije
pouzdan (mali uzorak); zato se konačan izbor ne vrši po win rate-u, već po
broju posjeta.
""")


# ----------------------------------------------------------------------
# Sekcija 4: Eksperimenti

def section_experiments():
    st.header("Eksperimenti")
    st.markdown("""
Jedna partija ne govori ništa o kvalitetu algoritma jer su agenti stohastički.
Zato se ovdje automatski odigrava **veliki broj partija** između izabranih
agenata, uz naizmjenično pravo prvog poteza, a mjere se: pobjede, remiji,
porazi, prosječno vrijeme odlučivanja i dužina partije.

Kompletna studija (svi parovi, svi brojevi simulacija) može se pokrenuti
i iz terminala: `python -m src.experiments.run_experiments`
""")
    with st.form("experiment_form"):
        col1, col2 = st.columns(2)
        display1 = col1.selectbox("Agent 1", list(AGENT_CHOICES), index=2)
        display2 = col2.selectbox("Agent 2", list(AGENT_CHOICES), index=0)
        n_games = st.number_input("Broj partija po konfiguraciji",
                                  min_value=10, max_value=2000, value=100, step=10)
        sims_selected = st.multiselect("Broj MCTS simulacija (po konfiguraciji)",
                                       SIM_CHOICES, default=[100, 500])
        c_value = st.slider("Eksploraciona konstanta C", 0.0, 3.0, 1.41, 0.01)
        save_csv = st.checkbox(f"Dopiši rezultate u `{RESULTS_CSV}`", value=True)
        submitted = st.form_submit_button("Pokreni eksperiment", type="primary")

    if not submitted:
        return

    token1, token2 = AGENT_CHOICES[display1], AGENT_CHOICES[display2]
    mcts_involved = is_mcts_token(token1) or is_mcts_token(token2)
    if mcts_involved and not sims_selected:
        st.warning("Izaberi bar jedan broj simulacija za MCTS agenta.")
        return
    sims_list = sorted(sims_selected) if mcts_involved else [None]

    pairing = f"{token1}_vs_{token2}"
    progress = st.progress(0.0, text="Pokrećem mečeve...")
    rows = []
    total = len(sims_list)
    for idx, sims in enumerate(sims_list):
        agent1 = make_agent(token1, n_simulations=sims or 100, exploration_c=c_value)
        agent2 = make_agent(token2, n_simulations=sims or 100, exploration_c=c_value)
        label = f"{display1} vs {display2}" + (f", {sims} simulacija" if sims else "")

        def update(done, n, idx=idx, label=label):
            progress.progress((idx + done / n) / total,
                              text=f"{label} — partija {done}/{n}")

        result = play_match(agent1, agent2, n_games=int(n_games),
                            alternate_starts=True, pairing=pairing,
                            n_simulations=sims,
                            exploration_c=round(c_value, 4) if mcts_involved else None,
                            progress_callback=update)
        rows.append(result.to_dict())
    progress.progress(1.0, text="Gotovo")

    df = pd.DataFrame(rows)
    show = df[["agent1", "agent2", "n_simulations", "n_games", "wins_agent1",
               "draws", "wins_agent2", "win_rate_agent1", "draw_rate",
               "loss_rate_agent1", "avg_time_agent1_ms", "avg_time_agent2_ms",
               "avg_game_length"]]
    st.dataframe(show, hide_index=True, use_container_width=True)

    if save_csv:
        os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
        if os.path.exists(RESULTS_CSV):
            df = pd.concat([pd.read_csv(RESULTS_CSV), df], ignore_index=True)
        df.to_csv(RESULTS_CSV, index=False)
        st.success(f"Rezultati sačuvani u `{RESULTS_CSV}` — pogledaj sekciju "
                   "*Grafikoni*.")
    st.download_button("Preuzmi rezultate (CSV)",
                       pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                       file_name="experiment_results.csv", mime="text/csv")


# ----------------------------------------------------------------------
# Sekcija 5: Grafikoni

def section_plots():
    st.header("Grafikoni rezultata")
    if not os.path.exists(RESULTS_CSV):
        st.warning(f"Nema fajla `{RESULTS_CSV}`. Pokreni eksperimente u sekciji "
                   "*Eksperimenti* ili iz terminala: "
                   "`python -m src.experiments.run_experiments`")
        return

    df = pd.read_csv(RESULTS_CSV)
    with st.expander(f"Sirovi podaci ({len(df)} redova)"):
        st.dataframe(df, hide_index=True, use_container_width=True)

    plots = [
        ("Uspješnost protiv Random agenta", viz.plot_win_rate_vs_simulations),
        ("Konvergencija ka optimalnoj (Minimax) strategiji", viz.plot_minimax_convergence),
        ("Vrijeme odlučivanja", viz.plot_decision_time),
        ("Basic MCTS protiv Heuristic MCTS", viz.plot_basic_vs_heuristic),
    ]
    columns = st.columns(2)
    shown = 0
    for title, plot_func in plots:
        fig = plot_func(df)
        if fig is None:
            continue
        with columns[shown % 2]:
            st.pyplot(fig)
        plt.close(fig)
        shown += 1
    if shown == 0:
        st.info("U CSV-u još nema parova agenata za koje se crtaju grafikoni "
                "(mcts/hmcts protiv random/minimax i mcts protiv hmcts).")

    if st.button(f"Sačuvaj grafikone u `{PLOTS_DIR}/`"):
        saved = viz.generate_all_plots(df, PLOTS_DIR)
        st.success("Sačuvano:\n" + "\n".join(f"- `{p}`" for p in saved))


# ----------------------------------------------------------------------
# Sekcija 6: Objašnjenje algoritma

def section_algorithm():
    st.header("Monte Carlo Tree Search — kako radi?")
    st.markdown("""
MCTS gradi **stablo pretrage** postepeno, kroz veliki broj iteracija.
Svaka iteracija ima četiri faze:
""")
    st.graphviz_chart("""
digraph mcts {
    rankdir=LR;
    bgcolor="transparent";
    node [shape=box, style="rounded,filled", fillcolor="#FBF5F0",
          color="#C9A48E", fontcolor="#2B2522", fontname="Helvetica"];
    edge [color="#8A8178", fontcolor="#6F6862", fontname="Helvetica"];
    S [label="1. Selection\\nUCT vodi kroz poznato stablo"];
    E [label="2. Expansion\\ndodaj novi čvor (potez)"];
    R [label="3. Simulation\\nodigraj partiju do kraja"];
    B [label="4. Backpropagation\\nažuriraj statistiku predaka"];
    S -> E -> R -> B;
    B -> S [label="ponovi N puta", style=dashed];
}
""")
    st.markdown("""
1. **Selection** - od korijena (trenutne pozicije) algoritam se spušta kroz
   već izgrađeni dio stabla. U svakom čvoru bira dijete sa najvećom **UCT**
   vrijednošću — kompromis između poteza koji su do sada bili dobri i poteza
   koji su premalo istraženi.
2. **Expansion** — kada stigne do čvora koji ima neisprobane poteze, jedan od
   njih dodaje u stablo kao novi čvor.
3. **Simulation (rollout)** — od novog čvora partija se odigra do kraja po
   jednostavnoj politici: *Basic MCTS* igra potpuno nasumično, a *Heuristic
   MCTS* koristi pravila „odigraj pobjedu → blokiraj poraz → centar → ugao →
   ivica".
4. **Backpropagation** — ishod simulacije (1 pobjeda, 0.5 remi, 0 poraz)
   vraća se uz stablo do korijena i ažurira brojače `visits` i `wins` svih
   čvorova na putu.

#### UCT formula
""")
    st.latex(r"UCT = \underbrace{\frac{w_i}{n_i}}_{\text{eksploatacija}}"
             r" + \underbrace{C\sqrt{\frac{\ln N}{n_i}}}_{\text{eksploracija}}")
    st.markdown("""
- $w_i$ — suma ishoda simulacija kroz potez $i$ (iz ugla igrača koji ga vuče),
- $n_i$ — broj posjeta poteza $i$,&nbsp; $N$ — broj posjeta roditelja,
- $C$ — eksploraciona konstanta (teorijski standard $\\sqrt{2} \\approx 1.41$).

**Eksploatacija** ($w_i/n_i$) raste za poteze koji su davali dobre rezultate.
**Eksploracija** raste za rijetko posjećene poteze (mali $n_i$) — i polako
raste svima dok roditelj skuplja posjete ($\\ln N$), pa nijedan potez nikad
nije trajno otpisan. Mali $C$ → pohlepna igra; veliki $C$ → previše lutanja.

#### Zašto je MCTS važan?

| | |
|---|---|
| Ne zahtijeva heurističku funkciju procjene pozicije | Rezultat je stohastički — kvalitet zavisi od broja simulacija |
| Anytime: prekini ga bilo kad, daće najbolji dosadašnji odgovor | Slabiji u taktički oštrim pozicijama („zamke") sa malo simulacija |
| Asimetrično stablo: računa tamo gdje je zanimljivo | Za velike igre traži mnogo simulacija/resursa |
| Radi za ogromne prostore stanja (Go: ~10¹⁷⁰) | |

**Primjene u praksi:** AlphaGo / AlphaZero (Go, šah, shogi), računarski
botovi za društvene i video igre, planiranje u robotici, kombinatorna
optimizacija, pa i testiranje softvera (pretraga prostora ulaza).
""")


# ----------------------------------------------------------------------
# Glavna navigacija

SECTIONS = {
    "Uvod": section_intro,
    "Igraj protiv AI-ja": section_play,
    "Analiza MCTS odluke": section_analysis,
    "Eksperimenti": section_experiments,
    "Grafikoni": section_plots,
    "Objašnjenje algoritma": section_algorithm,
}

st.sidebar.title("MCTS  Iks-Oks")
choice = st.sidebar.radio("Sekcija", list(SECTIONS), label_visibility="collapsed")
st.sidebar.markdown("---")
SECTIONS[choice]()
st.sidebar.caption("Projekat: *Implementacija naprednog algoritma za "
                   "pronalaženje optimalnih strategija u složenim igrama "
                   "(MCTS)*  Amil Kalender")