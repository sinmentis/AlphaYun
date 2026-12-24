"""
Matrix games: the round that is played at one state, once the value of every next state is known
"""
import numpy as np
from scipy.optimize import linprog

GAP = 1e-13  # wanted difference between the two bounds of solve_stages
LP_GAP = 1e-10  # difference from which an LP is tried, which is not more accurate than that


def solve_stage(M):
    """value and optimal mixed strategy of the row player (maximiser) of a matrix game"""
    lower = M.min(1)
    if lower.max() == M.max(0).min():  # saddle point in pure strategies
        return lower.max(), np.eye(M.shape[0])[lower.argmax()]
    m, k = M.shape
    # maximise v subject to x'M >= v for every column
    re = linprog(np.r_[np.zeros(m), -1], A_ub=np.c_[-M.T, np.ones(k)], b_ub=np.zeros(k),
                 A_eq=[np.r_[np.ones(m), 0]], b_eq=[1], bounds=[(0, None)] * m + [(None, None)],
                 method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                          "dual_feasibility_tolerance": 1e-10})
    if not re.success:
        raise RuntimeError(f"stage LP failed: {re.message}")
    x = np.where(re.x[:m] > 1e-12, re.x[:m], 0)
    x /= x.sum()
    return (x @ M).min(), x


def solve_stages(M, rows, columns):
    """
    Many matrix games at once: M[game, row, column] with entries from -1 to 1. rows and columns
    [game, action] say which actions exist.
    return:
        lower bounds, upper bounds, strategies of the row players, strategies of the column players
    The bounds are what the two returned strategies guarantee, so they hold whatever happens in
    the simplex method. Where they differ by more than LP_GAP an LP is tried as well.
    """
    B, m, k = M.shape
    # A missing action is an action that is worse than every other one
    M = np.where(columns[:, None, :], np.where(rows[:, :, None], M, -2.0), 2.0)
    x, y = np.zeros((B, m)), np.zeros((B, k))
    # Saddle points in pure strategies
    low, high = M.min(2), M.max(1)
    pure = low.max(1) == high.min(1)
    x[np.arange(B), low.argmax(1)] = 1
    y[np.arange(B), high.argmin(1)] = 1
    todo, basis = np.flatnonzero(~pure), None
    lower, upper = low.max(1), high.min(1)
    gap = np.where(pure, 0, np.inf)
    for _ in range(4):  # again from the last basis where rounding errors were too large
        if not len(todo):
            break
        p, q, basis = _simplex(M[todo], basis)
        low, high = _bounds(M[todo], p, q)
        better = gap[todo] > high - low  # not if the bounds are nan
        g = todo[better]
        lower[g], upper[g], x[g], y[g], gap[g] = low[better], high[better], p[better], q[better], (high - low)[better]
        rough = gap[todo] > GAP
        todo, basis = todo[rough], basis[rough]
    for g in np.flatnonzero(gap > LP_GAP):
        r, c = np.flatnonzero(rows[g]), np.flatnonzero(columns[g])
        try:
            low, p = solve_stage(M[g][np.ix_(r, c)])
            high, q = solve_stage(-M[g][np.ix_(r, c)].T)
        except RuntimeError:  # keep what there is, with its bounds
            continue
        if -high - low < gap[g]:
            lower[g], upper[g], x[g], y[g] = low, -high, 0, 0
            x[g, r], y[g, c] = p, q
    # Weights that are only rounding errors have to go, since in a game that can go on for ever
    # even a tiny chance of a bad action adds up. Weights that matter for the bounds stay.
    p, q = np.where(x < 1e-9, 0, x), np.where(y < 1e-9, 0, y)
    p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
    low, high = _bounds(M, p, q)
    fine = low >= lower - SMALL
    x[fine], lower[fine] = p[fine], low[fine]
    fine = high <= upper + SMALL
    y[fine], upper[fine] = q[fine], high[fine]
    return lower, upper, x, y


def _bounds(M, x, y):
    """what the strategies guarantee"""
    return (x[:, None] @ M)[:, 0].min(1), (M @ y[:, :, None])[:, :, 0].max(1)


SMALL = 1e-15  # reduced costs and weights above -SMALL count as not negative


def _simplex(M, start=None, max_pivots=200):
    """
    Simplex method for matrix games with entries from -2 to 2, all pivots in parallel, beginning
    at the bases `start` [game, row] of an earlier call if given
    return: strategies of the row players, strategies of the column players, last bases
    """
    B, m, k = M.shape
    # maximise sum(q) subject to (M + 3) q <= 1, q >= 0. The columns of the tableau are q, one
    # slack per row and the right side; the last row holds the reduced costs.
    T = np.zeros((B, m + 1, k + m + 1))
    T[:, :m, :k] = M + 3
    T[:, :m, k:-1] = np.eye(m)
    T[:, :m, -1] = 1
    basis = np.tile(k + np.arange(m), (B, 1))
    if start is not None:
        try:
            T[:, :m] = np.linalg.solve(np.take_along_axis(T[:, :m], start[:, None], 2), T[:, :m])
            basis = start.copy()
        except np.linalg.LinAlgError:  # a singular basis among them: begin at the slacks
            pass
    T[:, m] = ((basis < k)[:, None] @ T[:, :m])[:, 0]
    T[:, m, :k] -= 1
    x, y, last = np.zeros((B, m)), np.zeros((B, k + m)), basis.copy()
    games = np.arange(B)
    for i in range(max_pivots + 1):
        n = np.arange(len(T))
        cost, right = T[:, m, :-1], T[:, :m, -1]
        # Bland's rule after a while, because the steepest column can go round in circles
        enter = cost.argmin(1) if i < 30 else (cost < -SMALL).argmax(1)
        primal = cost[n, enter] < -SMALL
        done = ~primal & (right.min(1) >= -SMALL)
        if i == max_pivots:
            done[:] = True
        if done.any():
            x[games[done]] = T[done, m, k:-1]
            y[games[done][:, None], basis[done]] = T[done, :m, -1]
            last[games[done]] = basis[done]
            T, basis, games, enter, primal = T[~done], basis[~done], games[~done], enter[~done], primal[~done]
            if not len(T):
                break
            n = np.arange(len(T))
            cost, right = T[:, m, :-1], T[:, :m, -1]
        column = T[n, :, enter]
        positive = column[:, :m] > 1e-12
        ratio = np.where(positive, right / np.where(positive, column[:, :m], 1), np.inf)
        ties = ratio <= ratio.min(1, keepdims=True) + 1e-15
        leave = np.where(ties, basis, k + m).argmin(1)
        stuck = primal & ~positive.any(1)
        # Rounding errors can leave a strategy with negative weights at zero cost. Then a step of
        # the dual simplex method: the most negative weight leaves.
        d = np.flatnonzero(~primal)
        if len(d):
            leave[d] = right[d].argmin(1)
            row = T[d, leave[d], :-1]
            negative = row < -1e-12
            enter[d] = np.where(negative, cost[d] / np.where(negative, -row, 1), np.inf).argmin(1)
            stuck[d] = ~negative.any(1)
            column[d] = T[d, :, enter[d]]
        if stuck.any():  # give up; the bounds show how good the result is
            T[stuck, m, :-1], T[stuck, :m, -1] = np.abs(T[stuck, m, :-1]), np.abs(T[stuck, :m, -1])
            go = ~stuck
            n, column, leave, enter = n[go], column[go], leave[go], enter[go]
        pivot = T[n, leave] / column[np.arange(len(n)), leave][:, None]
        T[n] -= column[:, :, None] * pivot[:, None, :]
        T[n, leave] = pivot
        basis[n, leave] = enter
    x, y = np.maximum(x, 0), np.maximum(y[:, :k], 0)
    # nothing useful found: the best pure strategy
    x = np.where(x.sum(1, keepdims=True) > 1e-9, x, np.eye(m)[M.min(2).argmax(1)])
    y = np.where(y.sum(1, keepdims=True) > 1e-9, y, np.eye(k)[M.max(1).argmin(1)])
    return x / x.sum(1, keepdims=True), y / y.sum(1, keepdims=True), last
