"""
What the win probability tends to when both players hold much energy

With large stocks only a few numbers of the rule matter. For player i let c_i be the cost of his
top attack, d_i the cost of his defence against the top attack, e_i = min(d_i, c_i) the cheapest
way to answer it, and K_i the number of defences he may play in a row. Player i attacks with some
probability p whenever he may still defend, so in a fraction f_i(p) of the rounds, and spends
S_i(p) = k_i f_i(p) + e_i (1 - f_i(p)) per round. The probability P that player 1 wins solves
n/m = S_1(P) / S_2(1-P), if he holds n and his opponent m, and is 0 or 1 beyond the ends.
Here f_i(p) = p / (1 - (1-p)^(K_i+1)), which is p without a limit. k_i is c_i if the opponent has
a weaker attack that the defence of player i against the top attack does not stop. If the opponent has
none, player i may attack as rarely as he likes, and S_i is the constant (c_i + K_i e_i) / (K_i + 1),
which is e_i without a limit.

A limit says nothing exact about small stocks, and the approach can be slow. An example is
Rule(None, 3, 1, cover=True, defence_cost=1, player2=dict(max_defence=0, attack_cost=(None, 4, 1),
defence_cost=0, cover=False)). In the direction n : m = 3 : 2 the replacement law says 1, but the solved
values at m = 6, 12, 20, 28 (with caps of 2m) are 0.33, 0.31, 0.39, 0.47. Always compare with solved values.
"""
import numpy as np
from src.model.env import NEVER

# What is known about each case. This is the only place that states it.
LAWS = {
    "winner takes all": "proved for whoever has more top attacks in stock, n/c_1 against m/c_2 rounded down "
                        "(research/PROOFS.md, Theorem 3)",
    "share law": "proved, with an error of order log(s)/s at total energy s (research/PROOFS.md, Theorem 2)",
    "replacement law": "proved (research/MECHANISM.md, Theorem LK, and research/COUNTER_LIMITS.md, Section 8.5). "
                       "Convergence can be slow: at stocks of 30 the value can still be 0.5 away",
    "replacement law with limits": "proved only if the opponent's energy does not decide which defences are allowed "
                                   "(research/COUNTER_LIMITS.md, Section 8.5). Here it does, and the law rests on solved "
                                   "examples. Convergence is slow near the points where the law jumps",
    "defence limits": "Law KL: a proof is written (research/COUNTER_LIMITS.md, Theorem L), read by AI audits but by no human; "
                      "the frozen test met its support condition and, in one setting, also its falsification "
                      "condition (research/limit_test/RESULTS.md)",
    "none": "no law is known for this rule",
}


def _numbers(rule):
    """c, d, e, k, K of player 1"""
    L, opponent = rule.level, rule.mirror
    c = rule.cost[L]
    d = NEVER if rule.max_defence == 0 else rule.cost[-1]
    weaker = (opponent.cost[1:L] < NEVER).any() and not rule.cover
    # A defence that costs as much as the top attack is never needed, so its limit does not matter
    K = np.inf if rule.max_defence is None or d >= c else rule.max_defence
    return c, d, min(c, d), c if weaker else min(c, d), K


def law_name(rule):
    """which entry of LAWS applies"""
    one, two = _numbers(rule), _numbers(rule.mirror)
    for r, (c, d, e, k, K) in ((rule, one), (rule.mirror, two)):
        # both need a top attack that costs something; defences that cover must cost the same
        if not 1 <= c < NEVER or (k < c and len(set(r.cost[r.level + 1:])) > 1):
            return "none"
    replaced = any(k < c for c, d, e, k, K in (one, two))
    if any(K < np.inf for *_, K in (one, two)):
        return "replacement law with limits" if replaced else "defence limits"
    if all(d >= c for c, d, *_ in (one, two)):
        return "winner takes all"
    return "replacement law" if replaced else "share law"


def limit_law(rule, n, m):
    """
    The limit of the win probability of player 1 along the direction n : m, for numbers or arrays.
    Endless play counts as half a win. Where the limit jumps the value is 1/2 by convention.
    None if no law is known; LAWS[law_name(rule)] says how certain the law is.
    """
    if law_name(rule) == "none":
        return None
    n, m = np.asarray(n, float), np.asarray(m, float)
    (c1, _, e1, k1, K1), (c2, _, e2, k2, K2) = _numbers(rule), _numbers(rule.mirror)

    def spending(p, c, e, k, K):
        if k == e:  # he never has to attack, or attacking is as cheap as defending
            return np.full_like(p, e if K == np.inf else (c + K * e) / (K + 1))
        with np.errstate(all="ignore"):
            f = p if K == np.inf else np.where(p > 1e-12, p / (1 - (1 - p) ** (K + 1)), 1 / (K + 1))
        return k * f + e * (1 - f)

    def excess(p):  # falls with p; the law is where it is 0
        return n * spending(1 - p, c2, e2, k2, K2) - m * spending(p, c1, e1, k1, K1)

    low, high = np.zeros(np.broadcast(n, m).shape), np.ones(np.broadcast(n, m).shape)
    for _ in range(60):
        middle = (low + high) / 2
        up = excess(middle) > 0
        low, high = np.where(up, middle, low), np.where(up, high, middle)
    P = np.where(excess(np.ones_like(low)) >= 0, 1.0, np.where(excess(np.zeros_like(low)) <= 0, 0.0, (low + high) / 2))
    P = np.where(excess(np.zeros_like(low)) == excess(np.ones_like(low)), (np.sign(excess(low)) + 1) / 2, P)
    return P if P.ndim else float(P)


def play_outside(rule, policy, box, state):
    """
    Action probabilities of player 1 at a state outside the box for which policy was solved (box
    is the rule with the box as caps). The guarantee of the solution does not depend on this
    choice, because it already counts leaving the box as the worst case.

    With enough energy for the top attack he plays the strategy behind the law: the top attack with
    probability P, the cheapest way to answer one otherwise, and rarely a weaker attack. This can be
    far from optimal, because values can still be far from the law at stocks of 30 and more (see the
    top of this file). If a weaker attack is missing or stopped, that strategy attacks far too often,
    so then, and if no law is known, he plays as at the nearest state of the box. That is always
    possible, since more energy on either side never takes an action away.
    """
    s1, s2, k1, k2 = state
    L, legal = rule.level, rule.available_actions(s1, s2, k1)
    if law_name(rule) not in ("share law", "defence limits", "winner takes all") or not legal[L]:
        n1, n2, *_ = box.shape
        return policy[box.encode_state(min(s1, n1 - 1), min(s2, n2 - 1), k1, k2)]
    P = limit_law(rule, s1, s2)
    (c1, d1, e1, *_), (c2, _, e2, *_) = _numbers(rule), _numbers(rule.mirror)
    p = np.zeros(rule.n_max_actions)
    weaker = np.flatnonzero(legal[1:L]) + 1
    stock = (c2 - e2) * s1 + (c1 - e1) * s2
    if len(weaker) and stock > 0:
        p[weaker[rule.cost[weaker].argmin()]] = min((c2 - e2) * (e1 + (c1 - e1) * P) / stock, 1 - P)
    p[L] = P
    p[2 * L if legal[2 * L] and d1 < c1 else L] += 1 - p.sum()
    return p
