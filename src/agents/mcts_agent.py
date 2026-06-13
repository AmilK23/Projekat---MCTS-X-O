"""
mcts_agent.py — Monte Carlo Tree Search (MCTS) agent sa UCT selekcijom.

Algoritam u svakoj iteraciji prolazi kroz četiri standardne faze:

  1. Selection       — od korijena se, vođen UCT formulom, spušta kroz već
                       izgrađeni dio stabla do čvora koji nije do kraja razvijen;
  2. Expansion       — u stablo se dodaje jedno novo dijete (jedan neistraženi potez);
  3. Simulation      — od novog čvora se partija odigra do kraja po rollout
     (Rollout)         politici (kod osnovnog MCTS-a: potpuno slučajni potezi);
  4. Backpropagation — ishod simulacije (1 / 0.5 / 0) propagira se nazad uz
                       stablo i ažurira statistiku (visits, wins) svih predaka.

UCT (Upper Confidence Bounds):

    UCT = (wins / visits) + C * sqrt(ln(parent_visits) / visits)
          \______________/   \___________________________________/
           eksploatacija                 eksploracija

Eksploatacija favorizuje poteze koji su do sada davali dobre rezultate,
a eksploracija poteze koji su rijetko isprobani — konstanta C kontroliše
balans (teorijski standard je sqrt(2) ≈ 1.41).

Složenost jedne odluke: O(N · d) vremenski i O(N) memorijski, gdje je N broj
simulacija, a d maksimalna dubina partije (za Iks-Oks d ≤ 9) — svaka iteracija
prođe najviše d čvorova naniže/naviše i doda najviše jedan čvor u stablo.

Bitna implementaciona odluka: `wins` čvora se vodi iz ugla igrača koji je
ODIGRAO potez koji vodi u taj čvor (player_just_moved). Tako roditelj, birajući
dijete sa najvećim UCT, uvijek maksimizuje uspjeh SVOG igrača — to je
standardna formulacija za igre sa naizmjeničnim potezima.
"""

import math
import random

from .base_agent import Agent
from ..game.board import opponent

# Teorijski standardna vrijednost eksploracione konstante
DEFAULT_EXPLORATION_C = math.sqrt(2)


class MCTSNode:
    """Čvor stabla pretrage — čuva statistiku potrebnu za UCT formulu."""

    __slots__ = ("state", "parent", "action", "children",
                 "untried_actions", "visits", "wins", "player_just_moved")

    def __init__(self, state, parent=None, action=None):
        self.state = state                            # stanje NAKON poteza `action`
        self.parent = parent                          # roditelj (None za korijen)
        self.action = action                          # potez koji je doveo u ovo stanje
        self.children = []                            # razvijena djeca
        self.untried_actions = state.legal_actions()  # još nerazvijeni potezi
        self.visits = 0                               # broj prolazaka kroz čvor
        self.wins = 0.0                               # suma ishoda iz ugla player_just_moved
        self.player_just_moved = opponent(state.current_player)

    def is_fully_expanded(self):
        return not self.untried_actions

    def uct_value(self, exploration_c):
        """UCT = eksploatacija + eksploracija (vidi docstring modula)."""
        exploitation = self.wins / self.visits
        exploration = exploration_c * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration

    def best_uct_child(self, exploration_c):
        return max(self.children, key=lambda child: child.uct_value(exploration_c))


class MCTSAgent(Agent):
    """Osnovni (basic) MCTS agent sa slučajnim rollout-om."""

    def __init__(self, name="BasicMCTS", n_simulations=1000,
                 exploration_c=DEFAULT_EXPLORATION_C, seed=None):
        super().__init__(name)
        self.n_simulations = max(1, int(n_simulations))
        self.exploration_c = float(exploration_c)
        self.rng = random.Random(seed)

    def select_action(self, state):
        root = MCTSNode(state.clone())

        for _ in range(self.n_simulations):
            node = root

            # ---------- 1. Selection ----------
            # Spuštaj se kroz potpuno razvijene čvorove birajući najveći UCT,
            # dok ne dođeš do čvora sa neistraženim potezima ili terminalnog.
            while node.is_fully_expanded() and node.children:
                node = node.best_uct_child(self.exploration_c)

            # ---------- 2. Expansion ----------
            # Ako čvor ima neistražene poteze, razvij jedan (slučajno izabran).
            if node.untried_actions:
                index = self.rng.randrange(len(node.untried_actions))
                action = node.untried_actions.pop(index)
                child_state = node.state.clone()
                child_state.play(action)
                child = MCTSNode(child_state, parent=node, action=action)
                node.children.append(child)
                node = child

            # ---------- 3. Simulation / Rollout ----------
            # Od novog čvora odigraj partiju do kraja po rollout politici.
            rollout_state = node.state.clone()
            while not rollout_state.is_terminal():
                rollout_state.play(self._rollout_policy(rollout_state))

            # ---------- 4. Backpropagation ----------
            # Ishod simulacije ažurira sve pretke; svaki čvor knjiži rezultat
            # iz ugla igrača koji je odigrao njegov potez.
            while node is not None:
                node.visits += 1
                node.wins += rollout_state.result(node.player_just_moved)
                node = node.parent

        best_child = self._best_child(root)
        self._store_decision_info(root, best_child)
        return best_child.action

    def _rollout_policy(self, state):
        """Osnovni rollout: uniformno slučajan legalan potez.

        Podklase (HeuristicMCTSAgent) redefinišu ovu metodu — ostatak
        algoritma je identičan.
        """
        actions = state.legal_actions()
        return actions[self.rng.randrange(len(actions))]

    def _best_child(self, root):
        """Konačan izbor poteza: najposjećenije dijete ("robust child").

        Broj posjeta je stabilniji kriterijum od win rate-a: čvor sa odnosom
        2/2 = 100% ne smije pobijediti čvor sa 480/600 = 80% — prvi je
        jednostavno premalo istražen da bi mu se vjerovalo.
        """
        max_visits = max(child.visits for child in root.children)
        candidates = [c for c in root.children if c.visits == max_visits]
        if len(candidates) > 1:
            # Nerastavljeno po posjetama -> presudi win rate, pa slučajnost
            best_rate = max(c.wins / c.visits for c in candidates)
            candidates = [c for c in candidates if c.wins / c.visits == best_rate]
        return self.rng.choice(candidates)

    def _store_decision_info(self, root, best_child):
        """Objašnjivost odluke: statistika svih poteza iz korijena.

        Aplikacija iz ovoga prikazuje tabelu (potez, posjete, pobjede,
        win rate, UCT) — dokaz da MCTS ne bira nasumično, nego na osnovu
        statističkog istraživanja prostora poteza.
        """
        move_stats = []
        for child in sorted(root.children, key=lambda c: c.visits, reverse=True):
            move_stats.append({
                "action": child.action,
                "visits": child.visits,
                "wins": round(child.wins, 1),
                "win_rate": child.wins / child.visits,
                "uct": child.uct_value(self.exploration_c),
                "chosen": child is best_child,
            })
        self.last_decision_info.update({
            "agent": self.name,
            "simulations": self.n_simulations,
            "exploration_c": self.exploration_c,
            "chosen_action": best_child.action,
            "root_visits": root.visits,
            "move_stats": move_stats,
        })
