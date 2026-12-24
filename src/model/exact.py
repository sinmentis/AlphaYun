"""
Exact solution and exact evaluation of the game defined by Rule

A win is worth 1, a loss -1 and endless play 0, so V = 2P-1 with P the win probability.
Policies are arrays [state, action] seen from the player who acts; rows after
rule.n_states (terminal states) are ignored.

Value iteration started from 0 must not be used for undiscounted best responses: at every
finite horizon it pays to stall and gamble on the last round, so it converges to too high a
value. Best responses are therefore computed by policy iteration with linear solves.

"Exact" means exact up to floating point, as opposed to estimated from sampled games. The
linear systems become ill-conditioned when a game can only end through very unlikely actions.
Their accuracy is checked, and an ArithmeticError is raised rather than a doubtful value
returned. Probabilities below TINY count as 0. For policies with other very small entries
(roughly 1e-6 and less) expect errors up to about 1e-7.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.linalg import splu

EPS = 1e-11  # smallest gain of an action that counts as an improvement
TINY = 1e-12  # smaller probabilities of a policy are treated as 0
MAX_ERROR = 1e-8  # largest accepted error estimate of a linear solve


class Table(object):
    """All transitions of a rule: next_state[s, a, b] with a loss at index n and a win at n+1"""

    def __init__(self, rule):
        self.rule = rule
        self.n = n = rule.n_states
        nA = rule.n_max_actions
        self.legal = np.zeros((n, nA), bool)
        self.swap = np.zeros(n, int)  # the same state seen by the other player
        self.next_state = np.zeros((n, nA, nA), int)
        for s in range(n):
            s1, s2, k1, k2 = rule.decode_state(s)
            self.legal[s] = rule.available_actions(s1, s2, k1) > 0
            self.swap[s] = rule.encode_state(s2, s1, k2, k1)
        for s in range(n):
            state = rule.decode_state(s)
            for a in np.flatnonzero(self.legal[s]):
                for b in np.flatnonzero(self.legal[self.swap[s]]):
                    state2, result = rule.transition(state, a, b)
                    self.next_state[s, a, b] = rule.encode_state(*state2) if result == 0 else n + result - 1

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


def as_table(rule):
    return rule if isinstance(rule, Table) else Table(rule)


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
    x = np.where(re.x[:m] > TINY, re.x[:m], 0)
    x /= x.sum()
    return (x @ M).min(), x


@dataclass
class Solution:
    value: np.ndarray  # value of every state
    policy: np.ndarray  # equilibrium policy, with two rows of ones for the terminal states
    iterations: int
    change: float  # largest change of the value in the last iteration


def solve(rule, gamma=1.0, tol=1e-11, max_iter=20000, actions=None, strict=True):
    """
    Shapley iteration: V(s) <- value of the stage game at s with continuation values V.
    `actions` is an optional mask [state, action] that restricts both players. The iteration
    stops on a small change, which is not a proof: check the policy with `exploitability`.
    If max_iter is reached first, that is an error unless strict is False.

    The policy at s is optimal in the stage game of the last iteration that changed V(s), not
    in the final one. With the final values a winning player can be content to stay in a won
    state forever, which is worth 0; the last change is the one that made progress.
    """
    T = as_table(rule)
    actions = T.legal if actions is None else actions & T.legal
    # The game is symmetric, V(swap(s)) = -V(s), so half of the states are enough
    half = [s for s in range(T.n) if s < T.swap[s]]
    stages = {s: T.next_state[s][np.ix_(actions[s], actions[T.swap[s]])] for s in range(T.n)}

    def extend(V):
        return np.r_[gamma * V, -1, 1]

    V = np.zeros(T.n)
    last_stage = {s: extend(V)[stages[s]] for s in range(T.n)}
    for i in range(1, max_iter + 1):
        W, V_next = extend(V), np.zeros(T.n)
        for s in half:
            V_next[s] = solve_stage(W[stages[s]])[0]
            V_next[T.swap[s]] = -V_next[s]
        changes = np.abs(V_next - V)
        for s in np.flatnonzero((changes > 1e-14) | (V_next == 0)):
            last_stage[s] = W[stages[s]]
        change, V = changes.max(), V_next
        if change < tol:
            break
    else:
        if strict:
            raise RuntimeError(f"no convergence after {max_iter} iterations, change {change}")

    policy = np.zeros((T.n + 2, T.legal.shape[1]))
    policy[T.n:] = 1
    for s in range(T.n):
        policy[s, actions[s]] = solve_stage(last_stage[s])[1]
    return Solution(V, policy, i, change)


def _solve_chain(P, r, end, gamma):
    """
    Expected total reward of a Markov chain, endless play counts 0. P leaves out the terminal
    states, end is the probability to enter one of them.
    return:
        value of every state, estimate of the numerical error
    """
    n = P.shape[0]
    P = P.tocsr()
    P.eliminate_zeros()
    ends = np.ones(n, bool)
    if gamma == 1:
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
    A = sp.identity(ends.sum(), format="csc") - gamma * P[ends][:, ends].tocsc()
    # The probability to leave these states sooner or later is 1. Solving for it as well, from
    # leaving probabilities that are not computed as 1 - (staying), shows the accuracy of A.
    leave = 1 - gamma + gamma * (end + P @ (~ends).astype(float))
    try:
        x = splu(A).solve(np.c_[r[ends], leave[ends]])
    except RuntimeError as e:  # exactly singular
        raise ArithmeticError("the game ends too rarely to be evaluated in floating point") from e
    v[ends] = x[:, 0]
    return v, np.abs(x[:, 1] - 1).max()


def _check_error(error, max_error=MAX_ERROR):
    if not error < max_error:
        raise ArithmeticError(f"the game ends too rarely to be evaluated accurately, error about {error:.0e}")


def _action_model(T, policy):
    """
    Against policy: P[s, a, s'] as a sparse [s*a, s'] matrix, the win-loss reward r[s, a] and
    the probability end[s, a] that the round ends the game
    """
    n, nA = T.legal.shape
    prob = np.where(T.legal[:, :, None], policy[T.swap][:, None, :], 0)
    row = np.broadcast_to(np.arange(n * nA).reshape(n, nA, 1), prob.shape)
    M = sp.csr_matrix((prob.ravel(), (row.ravel(), T.next_state.ravel())), shape=(n * nA, n + 2))
    M.eliminate_zeros()
    loss, win = M[:, n:].toarray().T.reshape(2, n, nA)
    return M[:, :n], win - loss, win + loss


def evaluate(rule, policy1, policy2, gamma=1.0):
    """value of every state for player 1 when the players use policy1 and policy2"""
    T = as_table(rule)
    policy1, policy2 = T.check_policy(policy1), T.check_policy(policy2)
    P, r, end = _action_model(T, policy2)
    n, nA = T.legal.shape
    pick = sp.csr_matrix((policy1.ravel(), (np.repeat(np.arange(n), nA), np.arange(n * nA))), shape=(n, n * nA))
    v, error = _solve_chain(pick @ P, (policy1 * r).sum(1), (policy1 * end).sum(1), gamma)
    _check_error(error)
    return v


def best_response(rule, policy, gamma=1.0, max_iter=1000, start=None, max_error=MAX_ERROR):
    """
    Exact best response to a stationary policy by policy iteration
    return:
        value of every state for the responder, response policy (pure)
    The value is that of the returned policy, so it is always attained. start is the action per
    state to begin with (default: always charge); the value does not depend on it. max_error is
    the largest accepted estimate of the numerical error.
    """
    T = as_table(rule)
    P, r, end = _action_model(T, T.check_policy(policy))
    n, nA = T.legal.shape
    states = np.arange(n)
    action = np.zeros(n, int) if start is None else np.array(start)
    stays = end == 0
    for _ in range(max_iter):
        v, error = _solve_chain(P[states * nA + action], r[states, action], end[states, action], gamma)
        q = np.where(T.legal, r + gamma * (P @ v).reshape(n, nA), -np.inf)
        better = q.max(1) > v + EPS
        if better.any():
            action = np.where(better, q.argmax(1), action)
            continue
        # A gain below EPS per round can still add up over a very long game. Whether it does,
        # or is only rounding, shows in the value of the changed policy.
        better = q.max(1) > v + 1e-15
        if better.any():
            trial = np.where(better, q.argmax(1), action)
            v_trial, _ = _solve_chain(P[states * nA + trial], r[states, trial], end[states, trial], gamma)
            if (v_trial > v - EPS).all() and (v_trial > v + EPS).any():
                action = trial
                continue
        if gamma == 1:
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
        response = np.zeros((n + 2, nA))
        response[states, action] = 1
        response[n:] = 1
        return v, response
    raise ArithmeticError("policy iteration did not finish, the gains are too small for floating point")


def exploitability(rule, policy, gamma=1.0):
    """
    Exact exploitability of a policy, for every starting state: what a best response wins on
    average over the two seats. It is 0 for all states if and only if the policy is an
    equilibrium from everywhere. At equal states, such as the start of the game, it is simply
    the value of the best response.
    """
    T = as_table(rule)
    v, _ = best_response(T, policy, gamma)
    return (v + v[T.swap]) / 2


if __name__ == "__main__":
    import argparse, time
    from src.model.checkpoint import save_model
    from src.model.env import Rule

    parser = argparse.ArgumentParser(description="Solve the game exactly and save the policy")
    parser.add_argument('--model_file', type=str, help="filename of the model to be saved", default="exact.npz")
    parser.add_argument('--Smax', type=int, help="max energy level of the game", default=5)
    parser.add_argument('--Amax', type=int, help="max attack level of the game", default=3)
    parser.add_argument('--init_energy', type=int, help="energy of both players at the start", default=1)
    parser.add_argument('--max_defence', type=int, help="defences allowed in a row (default: no limit)", default=None)
    parser.add_argument('--gamma', type=float, help="discount", default=1.0)
    args = parser.parse_args()

    rule = Rule(args.Smax, args.Amax, args.init_energy, args.max_defence)
    start = time.time()
    table = Table(rule)
    solution = solve(table, args.gamma)
    expl = exploitability(table, solution.policy, args.gamma)
    print(f"{rule}, gamma {args.gamma}: {solution.iterations} iterations, {round(time.time() - start, 1)}s")
    print(f"exploitability: start {expl[rule.encode_state(args.init_energy, args.init_energy)]:.2e}, max {expl.max():.2e}")
    save_model(args.model_file, rule, nash=solution.policy, value=solution.value, gamma=args.gamma, expl=expl.max())
    print(f"model saved at {args.model_file}")
