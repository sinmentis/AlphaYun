"""Random rules, and the rules of the game written down a second time, without using src"""
from itertools import product

import numpy as np

from src.model.env import Rule


def random_rule(seed, cap=(2, 7), symmetric=None):
    """seeded; roughly half of the rules are symmetric unless asked otherwise"""
    rng = np.random.default_rng(seed)

    def player(levels):
        attack = list(range(1, levels + 1)) if rng.random() < .3 else sorted(rng.integers(rng.random() > .2, 5, levels))
        defence = 0 if rng.random() < .4 else int(rng.integers(4)) if rng.random() < .5 else rng.integers(0, 4, levels)
        n = int(rng.integers(*cap))
        return dict(n_max_energy=n, init_energy=int(rng.integers(0, min(n, 2) + 1)),
                    max_defence=[None, 0, 1, 2, 3][rng.integers(5)], attack_cost=[int(c) for c in attack],
                    defence_cost=defence if np.ndim(defence) == 0 else [int(c) for c in defence],
                    charge=int(rng.integers(1, 3)), cover=bool(rng.random() < .3))

    levels = int(rng.integers(1, 5))
    if symmetric is None:
        symmetric = rng.random() < .5
    if symmetric:
        return Rule(**player(levels))
    return Rule(**player(levels), player2=player(int(rng.integers(1, 5)) if rng.random() < .3 else levels))


class Reference:
    """
    One round of the game, from the wording of the rules. Actions are ("C", 0), ("A", level)
    and ("D", level); a state is ((energy, defences in a row), (energy, defences in a row)).
    """
    def __init__(self, rule):
        self.p = rule.players
        self.levels = max(len(p["attack_cost"]) for p in self.p)

    def cost(self, i, action):
        """None if the player does not have the action"""
        kind, level = action
        if kind == "C":
            return 0
        costs = self.p[i]["attack_cost" if kind == "A" else "defence_cost"]
        if isinstance(costs, int):
            return costs
        return costs[level - 1] if level <= len(costs) else None

    def legal(self, state, i):
        (energy, run), (opponent_energy, _) = state[i], state[1 - i]
        for action in [("C", 0), *product("AD", range(1, self.levels + 1))]:
            cost = self.cost(i, action)
            if cost is None or cost > energy:
                continue
            if action[0] == "D":
                threat = self.cost(1 - i, ("A", action[1]))
                limit = self.p[i]["max_defence"]
                if threat is None or threat > opponent_energy or (limit is not None and run >= limit):
                    continue
            yield action

    def stops(self, i, action, attack):
        """does the action of player i keep this attack of the other player from winning?"""
        kind, level = action
        if kind == "A":
            return level >= attack
        return kind == "D" and (level == attack or (self.p[i]["cover"] and level > attack))

    def play(self, state, actions):
        """next state and the winner (None, 0 or 1)"""
        for i in (0, 1):
            kind, level = actions[i]
            if kind == "A" and not self.stops(1 - i, actions[1 - i], level):
                return None, i
        after = []
        for i in (0, 1):
            p, (energy, run), kind = self.p[i], state[i], actions[i][0]
            energy = energy + p["charge"] if kind == "C" else energy - self.cost(i, actions[i])
            if p["n_max_energy"] is not None:
                energy = min(energy, p["n_max_energy"])
            after.append((energy, run + 1 if kind == "D" and p["max_defence"] is not None else 0))
        return tuple(after), None

    def number(self, action):
        """the action as src numbers it"""
        return {"C": 0, "A": 0, "D": self.levels}[action[0]] + action[1]
