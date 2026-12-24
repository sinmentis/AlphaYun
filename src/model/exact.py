"""
Exact solution and exact evaluation of the game defined by Rule, for any settings of the rule

A win is worth 1, a loss -1 and endless play 0, so V = 2P-1 with P the win probability if play
ends (in general P counts endless play as half a win). Policies are arrays [state, action] seen
from the player who acts: the policy of player 1 is indexed by the states of the rule, that of
player 2 by the states of rule.mirror. In a symmetric rule both use the same policy. Rows after
rule.n_states (terminal states) are ignored.

How a solution is checked. The equation "V(s) is the value of the round at s, given V" can have
many solutions if defences cost energy (research/PROOFS.md, Proposition 8), so solving it proves
nothing. Instead `solve` takes the two policies it has found and computes an exact best response
to each. What policy 1 still secures against its best response is a lower bound of the value of
the game, and policy 2 gives an upper bound in the same way. Endless play counts 0 in both. This
is a proof of the value (up to floating point) wherever the bounds meet, however the policies
were found; where they do not meet, the difference is reported.

Value iteration started from 0 must not be used for undiscounted best responses: at every
finite horizon it pays to stall and gamble on the last round, so it converges to too high a
value. Best responses are therefore computed by policy iteration with linear solves.

"Exact" means exact up to floating point, as opposed to estimated from sampled games. The
linear systems become ill-conditioned when a game can only end through very unlikely actions.
Their accuracy is checked, and an ArithmeticError is raised rather than a doubtful value
returned. Probabilities below TINY count as 0. For policies with other very small entries
(roughly 1e-6 and less) expect errors up to about 1e-7.
"""
from dataclasses import dataclass, replace
from functools import cached_property
import copy
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from src.model.env import NEVER
from src.model.stage import solve_stage, solve_stages

EPS = 1e-11  # smallest gain of an action that counts as an improvement
TINY = 1e-15  # smaller probabilities of a policy are treated as 0
MAX_ERROR = 1e-8  # largest accepted error estimate of a linear solve
# Largest table that is solved as a whole unless more is asked for, as a number of (state, action,
# action). It is a matter of memory (about a gigabyte) and time (minutes), not of the game.
MAX_ROUNDS = 5 * 10 ** 6
BOX_ENERGIES = 10000  # the same for boxes: most pairs of energies to try
VERSION = 2  # to be raised with every change that can alter a solution; old cached files are then ignored


class Table(object):
    """
    All rounds of a rule: next_state[s, a, b]. From index n on these are ways to end the game,
    and payoff says what they are worth: a loss at n, a win at n+1, a draw at n+2. Only a rule on
    a box uses the draw and further entries, see `outside`.

    box: the largest energies to consider if the rule has no caps, or higher ones. A move that
    takes a player above them leaves the box and ends the game with a value for player 1 that is
    certainly not too high. So the table is then a different game, whose value is a lower bound
    for the real one. This value depends on the discount gamma, which has to be given here too.
    """
    payoff = np.array([-1.0, 1, 0])
    box_gamma = None  # the discount that a table on a box was made for

    def __init__(self, rule, box=None, gamma=1.0):
        self.real_rule = rule
        self.rule = rule = rule if box is None else rule.capped(*box)
        self.symmetric = rule.symmetric and box is None
        self.n = n = rule.n_states
        s1, s2, k1, k2 = state = rule.decode_state(np.arange(n))
        self.swap = rule.mirror.encode_state(s2, s1, k2, k1)  # the same state seen by the other player
        self.legal = rule.available_actions(s1, s2, k1)
        self.legal2 = rule.mirror.available_actions(s2, s1, k2)  # actions of player 2, by states of player 1
        s, a, b = np.nonzero(self.legal[:, :, None] & self.legal2[:, None, :])
        state2, result = self.real_rule.legal_transition([x[s] for x in state], a, b)
        index = n + result - 1
        out = (result == 0) & ((state2[0] >= rule.shape[0]) | (state2[1] >= rule.shape[1]))
        if box is not None:
            self.box_gamma = gamma
            value = gamma * outside(self.real_rule, [x[out] for x in state2], gamma)
            self.payoff = np.r_[Table.payoff, np.setdiff1d(value, Table.payoff)]
            order = np.argsort(self.payoff)
            index[out] = n + order[np.searchsorted(self.payoff, value, sorter=order)]
        inside = (result == 0) & ~out
        index[inside] = rule.encode_state(*[x[inside] for x in state2])
        self.next_state = np.zeros((n, rule.n_max_actions, rule.n_max_actions), int)
        self.next_state[s, a, b] = index

    @cached_property
    def mirror(self):
        """the same table with the players exchanged"""
        if self.symmetric:
            return self
        T = copy.copy(self)
        T.rule, T.real_rule, T.swap = self.rule.mirror, self.real_rule.mirror, np.argsort(self.swap)
        T.legal, T.legal2 = self.legal2[T.swap], self.legal[T.swap]
        n = self.n
        T.next_state = np.r_[self.swap, n + 1, n, n + 2:n + len(self.payoff)][self.next_state[T.swap].transpose(0, 2, 1)]
        T.payoff = np.r_[Table.payoff, -self.payoff[3:]]
        T.mirror = self
        return T

    def restricted(self, legal, legal2):
        """the same game with fewer actions; both masks are indexed like legal and legal2"""
        T = copy.copy(self)
        T.__dict__.pop("mirror", None)
        T.legal, T.legal2 = self.legal & legal, self.legal2 & legal2
        return T

    def settled(self, won, lost):
        """the same game with these states counting as won and lost for player 1"""
        T = copy.copy(self)
        T.__dict__.pop("mirror", None)
        index = np.arange(self.n + len(self.payoff))
        index[:self.n][won], index[:self.n][lost] = self.n + 1, self.n
        T.next_state = index[self.next_state]
        T.next_state[won], T.next_state[lost] = self.n + 1, self.n
        return T

    def check_policy(self, policy):
        policy = np.asarray(policy, float)[:self.n]
        if policy.shape != self.legal.shape:
            raise ValueError(f"policy has shape {policy.shape}, the rule needs {self.legal.shape}")
        if not (policy >= 0).all() or np.abs(policy.sum(1) - 1).max() > 1e-8:
            raise ValueError("policy rows must be probability distributions")
        if policy[~self.legal].any():
            raise ValueError("policy plays an illegal action")
        policy = np.where(policy < TINY, 0, policy)
        return policy / policy.sum(1, keepdims=True)


def as_table(rule, gamma=1.0):
    if not isinstance(rule, Table):
        return Table(rule)
    if rule.box_gamma not in (None, gamma):
        raise ValueError(f"this table on a box was made for the discount {rule.box_gamma}, not {gamma}")
    return rule


def outside(rule, state, gamma=1.0):
    """
    A value that player 1 can certainly secure at states of any size:
    1 if always playing his top attack must win: the opponent pays for every answer to it and
      runs out of energy first (research/PROOFS.md, Theorem 3). With a discount gamma this is
      gamma^k, if the opponent can pay for k answers, because the win may come only after them
    0 if he has free, unlimited defences that stop everything, so that he never has to lose
    -1 otherwise, the worst case
    """
    s1, s2 = state[:2]
    L, opponent = rule.level, rule.mirror
    value = np.full(np.shape(s1), -1.0)
    if rule.max_defence is None and (rule.cost[L + 1:] == 0).all() and (rule.cover or L == 1):
        value[:] = 0
    top, answer = rule.cost[L], opponent.cost[L]
    if opponent.max_defence != 0:
        answer = min(answer, opponent.cost[-1])
    if top > 0 and answer > 0:
        wins = s1 // top > s2 // answer
        value[wins] = float(gamma) ** (s2 // answer)[wins]
    return value


@dataclass
class Solution:
    """
    All arrays but policy2 are indexed by the states of player 1. If the rule was solved on a
    box of states (`boxed`), `rule` is the rule with the box as cap, and the bounds hold for the
    real game.
    """
    rule: object
    value: np.ndarray  # value of every state, the middle of the bounds
    lower: np.ndarray  # proved bounds of the value
    upper: np.ndarray
    policy: np.ndarray  # policy of player 1, with rows of ones for the two terminal states
    policy2: np.ndarray  # policy of player 2, by the states of rule.mirror
    secured: np.ndarray  # what player 1 gets at least with `policy`, whatever the opponent does
    conceded: np.ndarray  # what player 1 gets at most against `policy2`
    iterations: int
    boxed: bool = False

    @property
    def gap(self):
        return self.upper - self.lower

    @property
    def exploitability(self):
        """what the policies lose to best responses, on average over the two seats"""
        return (self.conceded - self.secured) / 2


class Unsettled(ArithmeticError):
    """The bounds of the value do not meet; `solution` holds what was found"""

    def __init__(self, message, solution):
        super().__init__(message)
        self.solution = solution


def _bellman(T, V):
    """one round with continuation values V: values and optimal strategies of both players"""
    W = np.r_[V, T.payoff]
    if not T.symmetric:
        lower, upper, x, y = solve_stages(W[T.next_state], T.legal, T.legal2)
        return (lower + upper) / 2, x, y
    # V(swap(s)) = -V(s), so half of the states are enough
    s = np.flatnonzero(np.arange(T.n) <= T.swap)
    o = T.swap[s]
    lower, upper, x, y = solve_stages(W[T.next_state[s]], T.legal[s], T.legal2[s])
    y[s == o] = x[s == o]
    value, X, Y = np.zeros(T.n), np.zeros(T.legal.shape), np.zeros(T.legal.shape)
    value[s], X[s], Y[s] = (lower + upper) / 2, x, y
    value[o], X[o], Y[o] = -value[s], y, x
    value[s[s == o]] = 0
    return value, X, Y


def _iterate(T, V, discount, rounds=20, one_sided=False, max_iter=100):
    """
    Policies for a discount: a few rounds of value iteration, then Newton steps (both players
    play optimally given V, and V becomes the value of these two policies). Newton steps need not
    converge, so the best iterate is returned; its quality is judged by the caller.

    one_sided: only positive values of V are discounted. Then the policy of player 1 also secures V
    without a discount: V does not fall on average from round to round, and grows as long as it is
    positive, so play cannot go on forever at a positive V, and endless play is worth 0.
    """
    def discounted(V):
        return np.where(V > 0, 1 - discount, 1.0) if one_sided else np.full(T.n, 1 - discount)

    if one_sided:
        T = copy.copy(T)
        T.symmetric = False
    for _ in range(rounds):
        V = _bellman(T, discounted(V) * V)[0]
    best, last = (np.inf,), 0
    for i in range(1, max_iter + 1):
        gamma = discounted(V)
        W, X, Y = _bellman(T, gamma * V)
        change = np.abs(W - V).max()
        if change < best[0] / 2:
            last = i
        if change < best[0]:
            best = change, V, X, Y
        # Newton steps can wander for a while before they converge; later it is only rounding
        if change < 1e-13 or i - last >= (15 if best[0] > 1e-9 else 3):
            break
        try:
            V, error = _play(T, X, Y, gamma)
        except ArithmeticError:
            error = np.inf
        V = np.clip(V, -1, 1) if error < 1e-3 else W
    return *best[1:], i


def _bounds(T, X, Y, gamma):
    """what X secures and what Y concedes, for every state; X and Y are indexed by T's states"""
    def concede(T, Y, start):
        try:
            return _best_response(T, Y, gamma, start=start)[0]
        except ArithmeticError:  # no reliable number, so nothing is claimed
            return np.ones(T.n)

    conceded = concede(T, Y, X.argmax(1))
    if T.symmetric:
        return -conceded[T.swap], conceded
    M = T.mirror
    return -concede(M, X[M.swap], Y[M.swap].argmax(1))[T.swap], conceded


def solve(rule, gamma=1.0, tol=1e-6, strict=True, max_states=None, **box):
    """
    Value and optimal policies, see Solution. If the bounds of the value differ by more than tol
    in some state, that is an error unless strict is False. A finite rule is solved as a whole if
    it has at most max_states states (default: as many as MAX_ROUNDS allows). Any other rule is
    handed to `solve_on_boxes`, together with the arguments `box`.

    The undiscounted game is solved as the limit of discounted games, whose values tend to its
    value. A tiny discount also makes a winning player go on; without it he may be content to
    stay in a won state forever, which is worth 0. The bounds are those of the undiscounted game.

    There can be states whose value 1 no policy attains, only 1-eps for every eps. The policies
    are poor there and in the states before them. These states are found by a separate argument
    (`sure_wins`), and the bounds of the value then use that their value is 1.
    """
    if not isinstance(rule, Table) and (rule.n_states is None or rule.n_states > (max_states or most_states(rule))):
        return solve_on_boxes(rule, gamma=gamma, tol=tol, strict=strict, max_states=max_states, **box)
    T = as_table(rule, gamma)

    won, lost = np.zeros((2, T.n), bool)
    if gamma == 1:
        won = sure_wins(T)
        lost = won[T.swap] if T.symmetric else sure_wins(T.mirror)[T.swap]

    def attempts(T, V0):
        """policies to try, and the number of steps they took"""
        if gamma < 1:
            V, X, Y, n = _iterate(T, V0, 1 - gamma)
            yield X, Y, n
            # Newton steps can fail. Value iteration cannot: the distance to the value falls by
            # the factor gamma in every round, and is at most change / (1 - gamma).
            change, rounds = np.inf, 0
            while change > 1e-11 * (1 - gamma) and rounds < min(40 / (1 - gamma), 10000):
                W, X, Y = _bellman(T, gamma * V)
                change, V, rounds = np.abs(W - V).max(), W, rounds + 1
            yield X, Y, rounds
            return
        V = V0
        for discount in (1e-10, 1e-12, 1e-14):  # mostly the first one is enough
            V, X, Y, n = _iterate(T, V, discount, 20 if V is V0 else 0)
            yield X, Y, n
        V, M = V0, T.mirror
        for discount in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):  # otherwise step by step
            V, X, Y, n = _iterate(T, V, discount, 20 if V is V0 else 0)
            yield X, Y, n
            _, X, _, n = _iterate(T, V, discount, 0, one_sided=True)
            Y, n2 = X, 0
            if not T.symmetric:
                _, Y, _, n2 = _iterate(M, -V[M.swap], discount, 0, one_sided=True)
            yield X, Y[T.swap], n + n2

    def search(T, V0):
        """
        Policies X, Y and what they secure, and the best bounds of the value found on the way.
        Every bound comes from a policy, so the best one can be taken in each state. A policy
        that uses the better of two policies in each state is mostly at least as good as both.
        """
        X = Y = None
        steps = 0
        for i, (x, y, n) in enumerate(attempts(T, V0)):
            low, high = _bounds(T, x, y, gamma)
            steps += n
            if X is None:
                X, Y, secured, conceded = x, y, low, high
                lower, upper = low, high
            else:
                x2, y2 = np.where((low > secured)[:, None], x, X), np.where((high < conceded)[:, None], y, Y)
                for x, y, low, high in ((x, y, low, high), (x2, y2, *_bounds(T, x2, y2, gamma))):
                    lower, upper = np.maximum(lower, low), np.minimum(upper, high)
                    if low.sum() > secured.sum():
                        secured, X = low, x
                    if high.sum() < conceded.sum():
                        conceded, Y = high, y
            if (conceded - secured).max() < (1e-9 if i < 2 else 1e-7):
                break
        return lower, upper, secured, conceded, X, Y, steps

    lower, upper, secured, conceded, X, Y, steps = search(T.settled(won, lost),
                                                          np.where(won, 1.0, np.where(lost, -1.0, 0)))
    if won.any() or lost.any():  # the policies also have to say how to win
        low, high, secured, conceded, X, Y, n = search(T, np.where(won | lost, 0, (lower + upper) / 2))
        lower, upper, steps = np.maximum(lower, low), np.minimum(upper, high), steps + n
    # Bounds that cross by more than rounding show how inaccurate they are
    lower, upper = np.clip(np.minimum(lower, upper), -1, 1), np.clip(np.maximum(lower, upper), -1, 1)
    ones = np.ones((2, X.shape[1]))
    solution = Solution(T.rule, (lower + upper) / 2, lower, upper, np.r_[X, ones], np.r_[Y[T.mirror.swap], ones],
                        secured, conceded, steps)
    if strict and solution.gap.max() > tol:
        raise Unsettled(f"value known only up to {solution.gap.max():.1e}", solution)
    return solution


def most_states(rule):
    """states of the largest table that is solved without being asked for"""
    return MAX_ROUNDS // rule.n_max_actions ** 2


def solve_on_boxes(rule, states=None, gamma=1.0, tol=1e-6, max_states=None, strict=True, solver=solve):
    """
    Solution of a rule in which a player has no energy cap or a high one. The game is solved on a box of
    energies. A play that leaves the box counts for player 1 what he can certainly secure there
    (`outside`: usually a loss) in one game, and the mirror image of this in a second game. The
    values of these two games are bounds for the real value. The box grows until the bounds
    differ by less than tol at all `states` (default: the start of the game). If that takes more
    than max_states states, or a quarter of that while the last box brought the bounds hardly
    closer, it is an error unless strict is False. By default max_states is BOX_ENERGIES times the
    number of values of the defence counters, but not more than a finite rule may have.

    The policy of each player is the one that makes his own bound true, so `secured` and
    `conceded` hold in the real game, whatever he plays outside the box.
    `limit.play_outside` is what the playable game uses there.
    """
    states = [rule.start] if states is None else states
    if max_states is None:
        max_states = min(BOX_ENERGIES * rule.n_counter * rule.mirror.n_counter, most_states(rule))

    def largest(sizes, most):
        return max((n for n in sizes if rule.capped(n, n).n_states <= most), default=0)

    # Begin where every action is possible, if there is room for it
    least = max(1, *(max(s[:2]) for s in states))
    size = max(least, *(c for c in (*rule.cost, *rule.cost2) if c < NEVER)) + 1
    size = largest(range(least, size + 1), max_states)
    if not size:
        raise ValueError(f"even with energies up to {least} there are {rule.capped(least, least).n_states} states, "
                         f"more than max_states={max_states}")
    best = None
    while size:
        T = Table(rule, (size, size), gamma)
        if T.rule == rule:  # the box is the whole game
            return solver(Table(rule), gamma=gamma, tol=tol, strict=strict)
        one = solver(T, gamma=gamma, strict=False)
        two = one if rule.symmetric else solver(Table(rule.mirror, (size, size), gamma), gamma=gamma, strict=False)
        lower, upper = one.lower, -two.lower[T.swap]
        gap = max((upper - lower)[T.rule.encode_state(*s)] for s in states)
        closer = best is None or gap < best_gap / 2
        if best is None or gap < best_gap:
            best_gap, best = gap, Solution(T.rule, (lower + upper) / 2, lower, upper, one.policy, two.policy, one.secured,
                                           -two.secured[T.swap], one.iterations + two.iterations, boxed=True)
        if gap < tol:
            return best
        most = max_states if closer else max_states // 4
        size = largest(range(size + 1, size + max(size // 2, 1) + 1), most)
    if strict:
        raise Unsettled(f"value known only up to {best_gap:.1e} with energies up to {best.rule.n_max_energy}", best)
    return best


def sure_wins(T):
    """
    The states with value 1: from them player 1 wins with probability above 1-eps for every eps
    (de Alfaro, Henzinger and Kupferman, Concurrent reachability games, 2007).

    Y is a set of states that he tries never to leave except by winning, X the part of Y from
    which this is known to work. A state is added to X if actions A can be put in layers such
    that every reply b leads from some layer to X with positive probability, while no action of
    this or an earlier layer leaves Y against b. If each layer is played much more rarely than
    the one before, the chance to leave Y is small compared with that to get to X. By induction
    over X, with the layers of later states chosen last, he reaches a win and the chance to lose
    is at most eps times the chance to win. The largest Y with X = Y is returned.
    """
    Y = np.ones(T.n + 3, bool)
    Y[[T.n, T.n + 2]] = False
    while True:
        X = np.zeros(T.n + 3, bool)
        X[T.n + 1] = True
        while True:
            s = np.flatnonzero(Y[:T.n] & ~X[:T.n])
            legal = T.legal[s, :, None] & T.legal2[s, None, :]
            to_X = X[T.next_state[s]] & legal
            in_Y = Y[T.next_state[s]] | ~legal
            done = ~T.legal2[s]  # replies that are dealt with
            while True:
                A = T.legal[s] & (in_Y | done[:, None, :]).all(2)
                more = done | (to_X & A[:, :, None]).any(1)
                if (more == done).all():
                    break
                done = more
            if not done.all(1).any():
                break
            X[s[done.all(1)]] = True
        if (X == Y).all():
            return X[:T.n]
        Y = X


def _solve_chain(P, r, end, gamma=1.0):
    """
    Expected total reward of a Markov chain, endless play counts 0. P leaves out the terminal
    states, end is the probability to enter one of them. gamma is one discount or one per state,
    for entering it.
    return:
        value of every state, estimate of the numerical error
    """
    n = P.shape[0]
    # a discount is a chance that the game ends with 0
    end = end + P @ np.full(n, 1 - gamma)
    P = (P @ sp.diags(np.full(n, gamma))).tocsr()
    P.eliminate_zeros()
    # states that never reach the end of the game are worth 0; the rest is non-singular
    ends = end > 0
    while True:
        more = ends | (P @ ends.astype(float) > 0)
        if (more == ends).all():
            break
        ends = more
    v = np.zeros(n)
    if not ends.any():
        return v, 0.0
    A = sp.identity(ends.sum(), format="csc") - P[ends][:, ends].tocsc()
    # The probability to leave these states sooner or later is 1. Solving for it as well, from
    # leaving probabilities that are not computed as 1 - (staying), shows the accuracy of A.
    leave = end + P @ (~ends).astype(float)
    try:
        x = splu(A).solve(np.c_[r[ends], leave[ends]])
    except RuntimeError as e:  # exactly singular
        raise ArithmeticError("the game ends too rarely to be evaluated in floating point") from e
    v[ends] = x[:, 0]
    return v, np.abs(x[:, 1] - 1).max()


def _check_error(error, max_error=MAX_ERROR):
    if not error < max_error:
        raise ArithmeticError(f"the game ends too rarely to be evaluated accurately, error about {error:.0e}")


def _transitions(T, policy2):
    """Against policy2, given by the states of T: probabilities as a sparse [s*a, s'] matrix"""
    n, nA = T.legal.shape
    s, a, b = np.nonzero(T.legal[:, :, None] & (policy2 >= TINY)[:, None, :])
    return sp.csr_matrix((policy2[s, b], (s * nA + a, T.next_state[s, a, b])), shape=(n * nA, n + len(T.payoff)))


def _action_model(T, policy2, M=None):
    """
    The same split up: P[s, a, s'] without the terminal states, the expected payoff r[s, a] and
    the probability end[s, a] that the round ends the game
    """
    n, nA = T.legal.shape
    M = _transitions(T, policy2) if M is None else M
    ends = M[:, n:]
    return M[:, :n], (ends @ T.payoff).reshape(n, nA), (ends @ np.ones(len(T.payoff))).reshape(n, nA)


def _play(T, X, Y, gamma):
    """value of every state when the players use X and Y, both by the states of T, and its error"""
    P, r, end = _action_model(T, Y)
    n, nA = X.shape
    X = np.where(X < TINY, 0, X)
    pick = sp.csr_matrix((X.ravel(), (np.repeat(np.arange(n), nA), np.arange(n * nA))), shape=(n, n * nA))
    return _solve_chain(pick @ P, (X * r).sum(1), (X * end).sum(1), gamma)


def evaluate(rule, policy1, policy2, gamma=1.0):
    """value of every state for player 1 when the players use policy1 and policy2"""
    T = as_table(rule, gamma)
    v, error = _play(T, T.check_policy(policy1), T.mirror.check_policy(policy2)[T.swap], gamma)
    _check_error(error)
    return v


def best_response(rule, policy, gamma=1.0, max_iter=1000, start=None, max_error=MAX_ERROR):
    """
    Exact best response of player 1 to a stationary policy of player 2 by policy iteration.
    For the best response of player 2 to a policy of player 1 use rule.mirror.
    return:
        value of every state for the responder, response policy (pure)
    The value is that of the returned policy, so it is always attained. start is the action per
    state to begin with (default: the first legal one); the value does not depend on it. max_error is
    the largest accepted estimate of the numerical error.
    """
    T = as_table(rule, gamma)
    v, action = _best_response(T, T.mirror.check_policy(policy)[T.swap], gamma, max_iter, start, max_error)
    response = np.zeros((T.n + 2, T.legal.shape[1]))
    response[np.arange(T.n), action] = 1
    response[T.n:] = 1
    return v, response


def _certain_wins(T, M):
    """
    States from which player 1 can win with probability 1 against the transitions M, and an
    action for each. This depends only on which transitions are possible, so it is found without
    rounding errors, however long the game takes.
    """
    n, nA = T.legal.shape
    possible = (M > 0).astype(float)
    Y = np.ones(n + 3, bool)
    Y[[n, n + 2]] = False
    while True:
        # actions that never leave Y; X are the states that reach a win with some of them
        safe = T.legal & ~((possible @ (~Y).astype(float)).reshape(n, nA) > 0)
        X, how = np.zeros(n + 3, bool), np.zeros(n, int)
        X[n + 1] = True
        while True:
            good = safe & ((possible @ X.astype(float)).reshape(n, nA) > 0)
            new = good.any(1) & ~X[:n]
            if not new.any():
                break
            how[new] = good[new].argmax(1)
            X[:n] |= new
        if (X == Y).all():
            return X[:n], how
        Y = X


def _best_response(T, policy2, gamma, max_iter=1000, start=None, max_error=MAX_ERROR):
    M = _transitions(T, policy2)
    n, nA = T.legal.shape
    states = np.arange(n)
    action = T.legal.argmax(1) if start is None else np.array(start)
    if gamma == 1:
        won, how = _certain_wins(T, M)
        if won.any():  # these states count as won, so that rounding errors cannot hide it
            action = np.where(won, how, action)
            index = np.r_[np.where(won, n + 1, states), n, n + 1, n + 2]
            M = M.tocoo()
            M = sp.csr_matrix((M.data, (M.row, np.where(won[M.row // nA], n + 1, index[M.col]))), shape=M.shape)
    P, r, end = _action_model(T, policy2, M)
    entries = M.tocoo()
    origin = entries.row // nA
    moves = np.where(entries.col == origin, 0, entries.data)
    moving = np.bincount(entries.row, moves, n * nA).reshape(n, nA)  # probability to leave the state
    stays = end == 0
    for _ in range(max_iter):
        v, error = _solve_chain(P[states * nA + action], r[states, action], end[states, action], gamma)
        q = np.where(T.legal, r + gamma * (P @ v).reshape(n, nA), -np.inf)
        better = q.max(1) > v + EPS
        if better.any():
            action = np.where(better, q.argmax(1), action)
            continue
        if gamma == 1:
            # A tiny gain can still add up over a very long game. Whether it does, or is only
            # rounding, shows in the value of the changed policy. Gains are measured per change
            # of state, and summed from differences because q - v is too inaccurate.
            gain = moves * (np.r_[v, -1, 1, 0][entries.col] - v[origin])
            gain = np.bincount(entries.row, gain, n * nA).reshape(n, nA) / np.where(moving > 0, moving, 1)
            gain[~T.legal] = 0
            better = gain.max(1) > 1e-15
            trial = np.where(better, gain.argmax(1), action)
            v_trial, _ = _solve_chain(P[states * nA + trial], r[states, trial], end[states, trial], gamma)
            if (v_trial - v).max() > max(1e-14, 10 * (v - v_trial).max()):
                action = trial
                continue
            # The optimality equation has other solutions when gamma is 1: a losing player may
            # do better by never ending the game (worth 0). Look for a set of losing states
            # that he can stay in forever at no cost.
            hold = v < -EPS
            while hold.any():
                leaves = (P @ (~hold).astype(float)).reshape(n, nA) > 0
                ok = T.legal & stays & ~leaves & (q >= v[:, None] - EPS)
                keep = hold & ok.any(1)
                if (keep == hold).all():
                    break
                hold = keep
            if hold.any():
                action = np.where(hold, ok.argmax(1), action)
                continue
        _check_error(error, max_error)
        return v, action
    raise ArithmeticError("policy iteration did not finish, the gains are too small for floating point")


def exploitability(rule, policy, policy2=None, gamma=1.0, box=None):
    """
    Exact exploitability, for every starting state: what best responses to the two policies win
    on average over the two seats. It is 0 for all states if and only if the policies are an
    equilibrium from everywhere. Without policy2 both players use the same policy (symmetric
    rules only). At equal states of a symmetric rule, such as the start of the game, it is simply
    the value of the best response.

    box: the energies that the policies cover, if fewer than the rule allows. Leaving the box
    then counts as the worst case for the policy, so the result is an upper bound.
    """
    if isinstance(rule, Table):
        T, T2 = rule, rule.mirror
    else:
        T = Table(rule, box, gamma)
        T2 = T.mirror if box is None else Table(rule.mirror, box[::-1], gamma)
    if policy2 is None:
        if not T.real_rule.symmetric:
            raise ValueError("the players have different rules, so two policies are needed")
        policy2 = policy
    v2, _ = best_response(T.mirror, policy, gamma)
    v = v2 if policy2 is policy and T.real_rule.symmetric else best_response(T2.mirror, policy2, gamma)[0]
    return (v + v2[T.swap]) / 2


if __name__ == "__main__":
    import argparse, time
    from src.model.checkpoint import save_solution
    from src.model.cli import add_rule_arguments, rule_from_args, report

    parser = argparse.ArgumentParser(description="Solve the game exactly and save the policy")
    parser.add_argument('--model_file', type=str, help="filename of the model to be saved", default="exact.npz")
    parser.add_argument('--gamma', type=float, help="discount", default=1.0)
    parser.add_argument('--tol', type=float, help="largest accepted uncertainty of the value", default=1e-6)
    parser.add_argument('--max_states', type=int, default=None,
                        help="largest number of states to solve at once (default: what takes about a gigabyte of "
                             "memory). Rules with more states, or no energy cap, are solved on a box of energies")
    add_rule_arguments(parser)
    args = parser.parse_args()

    rule = rule_from_args(parser, args)
    print(*rule.describe(), sep="\n")
    start = time.time()
    try:
        solution = solve(rule, args.gamma, args.tol, strict=False, max_states=args.max_states)
    except ValueError as e:
        parser.error(str(e))
    print(f"solved in {round(time.time() - start, 1)}s, gamma {args.gamma}")
    report(rule, solution, args.tol)
    save_solution(args.model_file, rule, solution, gamma=args.gamma)
    print(f"model saved at {args.model_file}")
