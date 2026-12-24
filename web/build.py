#!/usr/bin/env python3
"""
Build index.html, the browser version of the game: one file without web requests.

The strategies come from the exact solver. They are stored as whole numbers, and the stored
version is the one that is checked: against its best response it may lose at most MAX_LOSS.
Run from the root of the repository: python web/build.py
"""
import base64, itertools, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # run without installation
import numpy as np
from src.model.env import Rule
from src.model.exact import Table, exploitability, solve

CAP, LEVELS, UNIT, MAX_LOSS = 10, 3, 65535, 3e-4
COSTS, LIMITS = (0, 1, 2, 3), (None, 3, 2, 1, 0)


def web_rule(cost, limit):
    return Rule(CAP, LEVELS, init_energy=1, max_defence=limit, defence_cost=cost)


def never_ends(rule, policy):
    """[state] chance that a game between two players of this policy goes on for ever"""
    n = rule.n_states
    step = np.zeros((n, n))
    for s in range(n):
        a, b, i, j = state = rule.decode_state(s)
        other = policy[rule.encode_state(b, a, j, i)]
        for x, y in itertools.product(np.flatnonzero(policy[s]), np.flatnonzero(other)):
            after, result = rule.transition(state, x, y)
            if result == 0:
                step[s, rule.encode_state(*after)] += policy[s, x] * other[y]
    ends = step.sum(1) < 1 - 1e-12  # states from which an end can be reached
    while (more := ends | (step[:, ends] > 0).any(1)).sum() > ends.sum():
        ends = more
    chance = np.ones(n)
    chance[ends] = np.linalg.solve(np.eye(ends.sum()) - step[np.ix_(ends, ends)], step[np.ix_(ends, ~ends)].sum(1))
    return chance


def solved_table(rule):
    """[state, 9]: 7 odds that add up to UNIT, the value and the chance of a draw, and the most a best response wins

    A state is a draw if best play on both sides never ends from there. Its value is one half, the same as
    for a game that never ends, so stopping there changes nothing in the solution.
    """
    table = Table(rule)
    solution = solve(table)
    policy = np.maximum(solution.policy[:rule.n_states], 0)
    odds = np.rint(policy / policy.sum(1, keepdims=True) * UNIT).astype(int)
    odds[np.arange(len(odds)), odds.argmax(1)] += UNIT - odds.sum(1)
    stored = np.ones((rule.n_states + 2, rule.n_max_actions))
    stored[:rule.n_states] = odds / UNIT
    loss = exploitability(table, stored).max()
    if loss > MAX_LOSS:
        raise ArithmeticError(f"{rule}: the stored strategy loses up to {loss}")
    value, draw = (1 + solution.value) / 2, never_ends(rule, stored[:rule.n_states])
    if np.abs(value[draw == 1] - .5).max(initial=0) > MAX_LOSS:
        raise ArithmeticError(f"{rule}: a draw is not worth one half")
    draw = np.where(draw == 1, UNIT, np.minimum(np.rint(draw * UNIT), UNIT - 1))  # UNIT marks the states that are draws
    return np.c_[odds, np.rint(value * UNIT), draw].astype(int), loss


def build():
    data, worst = {}, 0
    for cost, limit in itertools.product(COSTS, LIMITS):
        table, loss = solved_table(web_rule(cost, limit))
        worst = max(worst, loss)
        data[f"{cost},{'none' if limit is None else limit}"] = base64.b64encode(table.astype("<u2").tobytes()).decode()
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for mark, text in (("/*ENGINE*/", (HERE / "engine.js").read_text(encoding="utf-8")),
                       ("/*DATA*/", json.dumps(data, separators=(",", ":")))):
        if page.count(mark) != 1:
            sys.exit(f"template.html must contain {mark} once")
        page = page.replace(mark, text)
    out = HERE / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1024:.0f} kB, {len(data)} rules, a best response wins at most {worst:.1e} per game")


if __name__ == "__main__":
    build()
