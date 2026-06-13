# Monte Carlo Tree Search na primjeru igre Iks-Oks

**Tema:** Implementacija naprednog algoritma za pronalaženje optimalnih
strategija u složenim igrama (Monte Carlo Tree Search — MCTS)
**Autor:** Amil Kalender

## Opis projekta

Projekat implementira MCTS algoritam i testira ga na igri Iks-Oks
(Tic-Tac-Toe). Iks-Oks je izabran jer je mala igra koja se lako provjerava,
a postoji i optimalan protivnik (Minimax) sa kojim se MCTS može upoređivati.
Isti princip se može primijeniti i na složenije igre (Connect Four, Go,
Othello), bez izmjena u kodu agenta.

## Cilj projekta

1. Implementirati MCTS sa sve četiri faze (Selection, Expansion, Simulation,
   Backpropagation) i UCT formulom za selekciju poteza.
2. Napraviti interaktivnu aplikaciju za igranje protiv agenata.
3. Eksperimentalno upoređivati MCTS sa Random i Minimax agentima i mjeriti
   kako broj simulacija utiče na kvalitet odluka i vrijeme odlučivanja.

## Tehnologije

- Python 3.10+
- Streamlit (interfejs aplikacije)
- pandas, matplotlib, numpy (rezultati i grafikoni)

## Instalacija i pokretanje

```bash
pip install -r requirements.txt

# pokretanje aplikacije
streamlit run app.py

# eksperimenti iz terminala
python -m src.experiments.run_experiments

# manja/prilagođena studija, npr:
python -m src.experiments.run_experiments --games 100 --sims 10 100 1000

# testovi
python -m tests.test_core
```

## Struktura projekta

```text
.
├── app.py                  # Streamlit aplikacija
├── requirements.txt
├── README.md
│
├── src/
│   ├── game/
│   │   ├── board.py         # tabla 3x3
│   │   ├── rules.py         # provjera pobjede
│   │   └── game_state.py    # stanje igre
│   ├── agents/
│   │   ├── base_agent.py
│   │   ├── random_agent.py
│   │   ├── minimax_agent.py       # optimalan agent (negamax + keš)
│   │   ├── mcts_agent.py          # MCTS (4 faze + UCT)
│   │   ├── heuristic_mcts_agent.py
│   │   └── factory.py
│   ├── experiments/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── run_experiments.py
│   └── utils/
│       └── visualization.py
│
├── results/
│   ├── experiment_results.csv
│   └── plots/
│
└── tests/
    └── test_core.py
```

## MCTS ukratko

Svaka iteracija MCTS-a ima 4 faze:

1. **Selection** — od korijena se ide kroz stablo prema UCT formuli
2. **Expansion** — dodaje se jedan novi čvor (potez)
3. **Simulation** — od tog čvora se odigra partija do kraja
4. **Backpropagation** — rezultat (1 / 0.5 / 0) se vraća uz stablo

UCT formula:
```text
UCT = (wins / visits) + C * sqrt(ln(parent_visits) / visits)
```
Prvi dio (eksploatacija) favorizuje poteze koji su dosad bili dobri, a drugi
dio (eksploracija) favorizuje poteze koji su rijetko isprobani.

## Rezultati

Eksperimenti su rađeni za 200 partija po konfiguraciji (C = √2):

| Konfiguracija | 10 sim. | 100 sim. | 1000 sim. |
|---|---|---|---|
| Basic MCTS vs Random — pobjede | 79.0% | 93.5% | 94.5% |
| Basic MCTS vs Random — porazi | 11.0% | 2.0% | 0.0% |
| Heuristic MCTS vs Random — pobjede | 84.5% | 90.0% | 94.5% |

Kompletni rezultati su u `results/experiment_results.csv`, grafikoni u
`results/plots/`.

Zaključci:
- kvalitet MCTS odluka raste sa brojem simulacija
- protiv Minimaxa, MCTS sa više simulacija sve češće remizira (remi je
  optimalan ishod Iks-Oksa)
- Heuristic MCTS je stabilniji od Basic MCTS-a kada je broj simulacija mali
- vrijeme odlučivanja raste približno linearno sa brojem simulacija

## Moguće nadogradnje

- prebacivanje na drugu igru (Connect Four, Othello) preko istog
  `GameState` interfejsa
- paralelizacija simulacija
- korišćenje neuronske mreže umjesto rollout-a (AlphaZero pristup)