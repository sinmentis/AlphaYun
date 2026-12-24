#!/usr/bin/env python3
"""Regenerate the evidence about the ORIGINAL AlphaYun work (commit PINNED below).

Run:  python research/audit/reproduce_audit.py      (about a minute, one thread, fixed seeds)
Writes reproduce_audit_results.json beside this file. Needs numpy, scipy, gymnasium and git.

The rules are re-implemented here; nothing is imported from the working tree's src/. The shipped policy file is the
only project file loaded (its hash is checked). Part 6 runs the committed game.py, extracted with git into a temporary
folder, because that part is about a bug in that file.

Rules (cap 5, 3 levels). State (own energy, opponent energy). Actions: 0 = Charge, 1-3 = Attack k (cost k),
4-6 = Defend k (free; legal only if the opponent can afford Attack k). The higher attack wins, equal attacks cancel,
Defend k stops only Attack k, any other attack wins. Win = +1, loss = -1, endless play = 0.
Discount g: a win in round t is worth g^(t-1), the project's own Q-learning convention.

Regret of a policy at a state = value of an exact best response to it minus the value of the game there.
What this does not show:
* The project's published 0.037 +- 0.038 is not an estimate of this regret. It is a mean of max(payoff, 0) over the
  project's own population, undiscounted, from uniformly random starts, in an environment that stops on a repeated state
  or after 20 rounds, reported over 3 runs. Part 2 says which numbers are closest to it and scores the bot there too.
* "Zero by construction" (part 5) is about the true meta-Nash mixture. train.py logs a different quantity: it scores the
  state-by-state AVERAGED policy with sampled games. That one is not zero, even without noise.
* The PSRO stall (part 4) is the robust finding. The iteration and regret at the stall depend on how ties are broken
  along the way (many best responses are tied in early iterations), so they are examples and may differ with another
  scipy version. Part 4 repeats every run with random tie-breaking.
* Everything is for cap 5. The committed playable game has no cap, starts at 0 energy, allows any Defend level at any time
  and limits consecutive defences.

Undiscounted best responses are NOT computed by value iteration from zero (that overstates them). They come from policy
iteration with linear solves, and each one carries a certificate; see best_response().
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import contextlib, hashlib, io, json, subprocess, sys, tarfile, tempfile, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linprog

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINNED = "fd1bb5e622316d859ec71542ac1e10c75590e638"                       # HEAD when the audit was written
BOT = "src/model/ckpts/bot.ckpt"
BOT_SHA = "ce2f356b63e804b56cc3e4b88891f175d1ca6cc0c8a3ff762d2ab89c08518d55"
SMAX, L, SEED = 5, 3, 20261224

# ------------------------------------------------------------------ rules
N, NS, NA = SMAX + 1, (SMAX + 1) ** 2, 2 * L + 1
LOSS, WIN = NS, NS + 1                    # terminal indices
OWN, OPP = np.divmod(np.arange(NS), N)
SWAP = OPP * N + OWN
START = N + 1                             # (1,1)
NAMES = ["C"] + [f"A{k}" for k in range(1, L + 1)] + [f"D{k}" for k in range(1, L + 1)]
MASK = np.array([[a == 0 or (a <= L and a <= i) or (a > L and a - L <= j) for a in range(NA)]
                 for i, j in zip(OWN, OPP)])


def st(s):
    return f"({OWN[s]},{OPP[s]})"


def winner(a, b):
    """+1 if action a beats action b, -1 if it loses to it, 0 if play goes on."""
    atk_a, atk_b = (a if 1 <= a <= L else 0), (b if 1 <= b <= L else 0)
    if atk_a > atk_b and b != atk_a + L:
        return 1
    if atk_b > atk_a and a != atk_b + L:
        return -1
    return 0


def table(outcome=winner):
    T = np.full((NS, NA, NA), -1)
    for s in range(NS):
        for a in np.flatnonzero(MASK[s]):
            for b in np.flatnonzero(MASK[SWAP[s]]):
                w = outcome(a, b)
                i = min(OWN[s] + (a == 0), SMAX) - (a if 1 <= a <= L else 0)
                j = min(OPP[s] + (b == 0), SMAX) - (b if 1 <= b <= L else 0)
                T[s, a, b] = WIN if w > 0 else LOSS if w < 0 else i * N + j
    return T


T0 = table()


# ------------------------------------------------------------------ exact evaluation and best responses
def induced(T, opp, seat=0):
    """Decision problem of one seat against a fixed Markov opponent (opp is indexed from the opponent's own view).
    P[s,a,s'] in the responder's own view, r[s,a] = P(win now) - P(loss now)."""
    P, r = np.zeros((NS, NA, NS)), np.zeros((NS, NA))
    for s in range(NS):
        for a in np.flatnonzero(MASK[s]):
            for b in np.flatnonzero(opp[SWAP[s]] > 0):
                w = opp[SWAP[s], b]
                t = T[s, a, b] if seat == 0 else T[SWAP[s], b, a]
                if t < NS:
                    P[s, a, t if seat == 0 else SWAP[t]] += w
                else:
                    r[s, a] += w * (1 if (t == WIN) == (seat == 0) else -1)
    return P, r


def evaluate(P, r, g):
    """Value of a Markov chain with one-step reward r. At g=1 endless play scores 0: states that cannot reach the end of
    the game get 0, and the linear system on the remaining states is non-singular."""
    v = np.zeros(NS)
    if g < 1:
        return np.linalg.solve(np.eye(NS) - g * P, r)
    live = P.sum(1) < 1 - 1e-12
    while True:
        new = live | ((P[:, live] > 0).any(1))
        if (new == live).all():
            break
        live = new
    k = np.flatnonzero(live)
    v[k] = np.linalg.solve(np.eye(len(k)) - P[np.ix_(k, k)], r[k])
    return v


CERT = {"n": 0, "worst_residual": 0.0}


def best_response(opp, g, T=T0, seat=0, return_q=False):
    """Exact best response (value, pure policy) by policy iteration.
    Certificate: v is attained by the returned policy, so it is a lower bound. If also v >= r_a + g P_a v for every a,
    then v bounds every strategy, with or without memory, provided that at g=1 v >= 0 wherever the responder can keep
    the game going for ever. All of this is checked on every call."""
    P, r = induced(T, opp, seat)
    idx, pol = np.arange(NS), np.zeros(NS, int)
    for h in ([g] if g < 1 else [0.9, 0.99, 0.999, 0.9999, 1 - 1e-6, 1.0]):
        for _ in range(200):
            v = evaluate(P[idx, pol], r[idx, pol], h)
            q = np.where(MASK, r + h * (P @ v), -np.inf)
            better = q.max(1) > q[idx, pol] + 1e-12
            if not better.any():
                break
            pol = np.where(better, q.argmax(1), pol)
        else:
            raise RuntimeError("policy iteration did not stop")
    residual = float((q.max(1) - v).max())
    assert residual < 1e-9, residual
    if g == 1:
        W = np.ones(NS, bool)                       # states where the responder can avoid the end of the game for ever
        while True:
            safe = MASK & (P[:, :, W].sum(2) > 1 - 1e-12)
            new = W & safe.any(1)
            if (new == W).all():
                break
            W = new
        assert not W.any() or v[W].min() > -1e-9
    CERT["n"] += 1
    CERT["worst_residual"] = max(CERT["worst_residual"], residual)
    return (v, pol, q) if return_q else (v, pol)


# ------------------------------------------------------------------ exact solution: Shapley operator with one LP per state
def matrix_game(M):
    m, n = M.shape
    if m == 1 or n == 1:
        x, y = np.zeros(m), np.zeros(n)
        i, j = (0, M[0].argmin()) if m == 1 else (M[:, 0].argmax(), 0)
        x[i] = y[j] = 1
        return M[i, j], x, y
    re = linprog(np.r_[np.zeros(m), -1.0], A_ub=np.c_[-M.T, np.ones(n)], b_ub=np.zeros(n),
                 A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * m + [(None, None)], method="highs-ds")
    assert re.status == 0, re.message
    x, y = np.maximum(re.x[:m], 0), np.maximum(-re.ineqlin.marginals, 0)
    return re.x[m], x / x.sum(), y / y.sum()


def solve(g, T=T0, allowed=MASK, symmetric=True):
    """Returns V, x, y (stage-optimal policies, each indexed from its owner's view), iterations.
    The fixed point only proposes a solution; callers check it with best_response on both sides."""
    V, x, y = np.zeros(NS), np.zeros((NS, NA)), np.zeros((NS, NA))
    states = [s for s in range(NS) if not symmetric or OWN[s] <= OPP[s]]
    for it in range(1, 2000):
        ext, TV = np.r_[g * V, -1.0, 1.0], np.zeros(NS)
        for s in states:
            A, B = np.flatnonzero(allowed[s]), np.flatnonzero(allowed[SWAP[s]])
            v, p, q = matrix_game(ext[T[np.ix_([s], A, B)][0]])
            TV[s] = v
            x[s], y[SWAP[s]] = 0, 0
            x[s, A], y[SWAP[s], B] = p, q
            if symmetric:
                if OWN[s] == OPP[s]:
                    TV[s] = 0
                    y[s] = x[s]
                else:
                    TV[SWAP[s]] = -v
                    x[SWAP[s]], y[s] = y[SWAP[s]], x[s]
        if abs(TV - V).max() < 1e-13:
            break
        V = TV
    return V, x.copy(), y.copy(), it


def summary(reg):
    return {"from_1_1": reg[START], "mean_36_states": reg.mean(), "worst": reg.max(),
            "worst_state_responder_view": st(int(reg.argmax()))}


# ------------------------------------------------------------------ Monte Carlo, with its own arithmetic rules (no table)
def playout(resp, opp, start, games, g, rng, truncate=False):
    """Mean discounted score of the pure policy resp against opp, its standard error, and unfinished games.
    start is a state, or None for uniformly random starts. truncate=True stops a game, with score 0, as the project's
    YunEnv does: when a state reached earlier is reached again (the starting state does not count) or after 20 rounds."""
    s0 = rng.integers(0, NS, games) if start is None else np.full(games, start)
    i, j, cut, seen = OWN[s0], OPP[s0], 0, np.zeros((games if truncate else 0, NS), bool)
    score, alive, cdf = np.zeros(games), np.arange(games), opp.cumsum(1)
    for t in range(5000):
        if not len(alive):
            break
        a = resp[i * N + j]
        o = j * N + i
        b = np.minimum((rng.random(len(o))[:, None] * cdf[o, -1:] >= cdf[o]).sum(1), NA - 1)
        ka, kb = np.where((a >= 1) & (a <= L), a, 0), np.where((b >= 1) & (b <= L), b, 0)
        win = (ka > kb) & (b - L != ka)
        lose = (kb > ka) & (a - L != kb)
        score[alive] = g ** t * (win.astype(float) - lose)
        i, j = np.minimum(i + (a == 0), SMAX) - ka, np.minimum(j + (b == 0), SMAX) - kb
        assert i.min() >= 0 and j.min() >= 0
        on = ~(win | lose)
        if truncate:
            now = i * N + j
            stop = on & (seen[alive, now] | (t + 1 >= 20))
            seen[alive, now] = True
            cut += int(stop.sum())
            on &= ~stop
        alive, i, j = alive[on], i[on], j[on]
    if truncate:
        return score.mean(), score.std() / games ** 0.5, cut / games
    return score.mean(), score.std() / games ** 0.5, len(alive)


# ------------------------------------------------------------------ PSRO as in the project, but with no sampling error
def pure(pol):
    return np.eye(NA)[pol]


def payoffs(new, pop, g):
    """Exact payoff of pure policy new against each member of pop, averaged over the 36 starts (as the project does)."""
    k, idx = len(pop), np.arange(NS)
    t = np.stack([T0[idx, new, p[SWAP]] for p in pop])
    P = np.zeros((k, NS, NS + 2))
    P[np.arange(k)[:, None], idx[None], t] = 1
    r = P[:, :, WIN] - P[:, :, LOSS]
    return np.linalg.solve(np.eye(NS)[None] - g * P[:, :, :NS], r[..., None])[..., 0].mean(1)


def meta_nash(R, rng=None):
    """Weights p >= 0 with sum 1 and R p <= 0. rng picks a random vertex of the solution set."""
    k = len(R)
    c = np.ones(k) if rng is None else rng.random(k)
    re = linprog(c, A_ub=R, b_ub=np.zeros(k), A_eq=np.ones((1, k)), b_eq=[1.0], bounds=(0, 1), method="highs")
    assert re.status == 0, re.message
    p = np.maximum(re.x, 0)
    return p / p.sum()


def meta_nash_width(R):
    """Largest spread of any weight over the whole set of meta-Nash solutions (0 = the solution is unique)."""
    k = len(R)
    f = lambda c: linprog(c, A_ub=R, b_ub=np.full(k, 1e-12), A_eq=np.ones((1, k)), b_eq=[1.0], method="highs-ds").fun
    return max(-f(-e) - f(e) for e in np.eye(k))


def first_policy(rng):
    return np.where(MASK, rng.random((NS, NA)), -1).argmax(1)


def psro(seed, g, Vg, max_iter=150, tries=20, path=0):
    """Exact payoffs, exact meta-Nash, exact best response, one discount, state-by-state averaging as in the project.
    Stops when the best response is already in the population. Then it tries to escape with random meta-Nash vertices and
    random tie-breaking between equally good responses; it goes on if any try gives a new policy.
    path > 0 repeats the run from the same first policy but, at every iteration, takes a random vertex of the meta-Nash set
    and breaks ties between equally good responses at random.
    For path = 0, 'forks' counts iterations where one random objective gave different weights (a lower bound on the
    number of iterations where the meta-Nash weights are not unique), and 'tied' those with tied best responses."""
    rng = np.random.default_rng([SEED, seed])
    pop, R = [first_policy(rng)], np.zeros((1, 1))
    alt, forks = np.random.default_rng([SEED, seed, path, 1]), 0
    tied = 0
    curve, metric_mix, metric_avg, snapshots, escapes = [], [], [], {}, 0
    for it in range(1, max_iter + 1):
        done = True
        for attempt in range(tries + 1):
            p = meta_nash(R, rng if attempt else alt if path else None)
            if not attempt and not path:
                forks += abs(meta_nash(R, alt) - p).max() > 1e-6
            avg = np.tensordot(p, np.stack([pure(q) for q in pop]), 1)
            v, pol, q = best_response(avg, g, return_q=True)
            if attempt or path:                           # any action within 1e-10 of the best is still a best response
                pol = np.where(q >= q.max(1, keepdims=True) - 1e-10, (alt if path else rng).random(q.shape), -1).argmax(1)
            if not attempt:
                reg = v - Vg
                curve.append(reg)
                metric_mix.append(np.maximum(R @ p, 0).mean())   # the project's metric, applied to the true mixture
                P, r = induced(T0, avg)                          # the project's metric, applied to the averaged policy
                metric_avg.append(np.mean([max(evaluate(P[np.arange(NS), m], r[np.arange(NS), m], g).mean(), 0)
                                           for m in pop]))
                snapshots[it] = (list(pop), p)
                ties = int((np.where(MASK, q, -np.inf) >= q.max(1, keepdims=True) - 1e-10).sum()) - NS
                tied += ties > 0
            if not any((pol == m).all() for m in pop):
                done = False
                escapes += attempt > 0
                break
        if done:
            break
        row = payoffs(pol, pop, g)
        R = np.block([[R, -row[:, None]], [row[None], np.zeros((1, 1))]])
        pop.append(pol)
    return dict(curve=curve, mix=metric_mix, avg=metric_avg, snaps=snapshots, stuck=done, escapes=escapes, iters=it,
                width=meta_nash_width(R) if done else None, ties=ties, forks=int(forks), tied=int(tied))


def double_oracle(seed, g, Vg, tol=1e-8, max_iter=60):
    """Same first policy and same oracle. The population only says which actions are allowed in each state; the
    restricted stochastic game is then solved state by state."""
    pol = first_policy(np.random.default_rng([SEED, seed]))
    allowed, curve = pure(pol).astype(bool), []
    for it in range(1, max_iter + 1):
        x = solve(g, allowed=allowed)[1]
        v, pol = best_response(x, g)
        curve.append(v - Vg)
        if curve[-1].max() < tol:
            break
        before = allowed.sum()
        allowed = allowed | pure(pol).astype(bool)
        assert allowed.sum() > before, "double oracle stuck"
    return curve, int(allowed.sum())


def mixture_exploitability(pop, p, g):
    """Exact value from (1,1) of a best response WITH memory against the true mixture (one member drawn per game).
    The responder's state is (energies, set of members consistent with the play so far)."""
    keep = {}                                              # merge identical members, drop zero weights
    for m, w in zip(pop, p):
        if w > 1e-12:
            keep[tuple(m)] = keep.get(tuple(m), 0) + w
    mem, w = np.array(list(keep)), np.array(list(keep.values()))

    @lru_cache(None)
    def single(k):
        return best_response(pure(mem[k]), g)[0]

    memo = {}

    def value(S, s0):
        if len(S) == 1:
            return single(S[0])[s0]
        if (S, s0) in memo:
            return memo[S, s0]
        W, const, stay, todo = w[list(S)].sum(), {}, {}, [s0]
        while todo:                                        # states reachable while the set S stays the same
            s = todo.pop()
            if s in const:
                continue
            groups = {}
            for k in S:
                groups.setdefault(mem[k][SWAP[s]], []).append(k)
            const[s], stay[s] = {}, {}
            for a in np.flatnonzero(MASK[s]):
                c, n = 0.0, None
                for b, G in groups.items():
                    t, wg = T0[s, a, b], w[G].sum() / W
                    if t >= NS:
                        c += wg * (1 if t == WIN else -1)
                    elif len(groups) == 1:
                        n = t
                        todo.append(t)
                    else:
                        c += wg * g * value(tuple(G), t)
                const[s][a], stay[s][a] = c, n
        u = dict.fromkeys(const, 0.0)
        for _ in range(5000):                              # discounted (g<1), so plain iteration is a contraction
            d = 0.0
            for s in u:
                z = max(c + (0 if stay[s][a] is None else g * u[stay[s][a]]) for a, c in const[s].items())
                d, u[s] = max(d, abs(z - u[s])), z
            if d < 1e-13:
                break
        for s in u:
            memo[S, s] = u[s]
        return u[s0]

    assert g < 1
    sys.setrecursionlimit(10000)
    return value(tuple(range(len(w))), START), len(w)


# ------------------------------------------------------------------ the parts
def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def load_bot():
    raw = (ROOT / BOT).read_bytes() if (ROOT / BOT).exists() else b""
    where = "working tree"
    if hashlib.sha256(raw).hexdigest() != BOT_SHA:
        raw, where = git("show", f"{PINNED}:{BOT}"), "pinned commit (working-tree file differs)"
    assert hashlib.sha256(raw).hexdigest() == BOT_SHA
    pi = np.load(io.BytesIO(raw), allow_pickle=False)[:NS]
    assert (pi[~MASK] == 0).all() and abs(pi.sum(1) - 1).max() < 1e-9
    return pi / pi.sum(1, keepdims=True), where


def optimal_width(g, V):
    """Largest spread of any action probability over the set of stage-optimal strategies, by state."""
    ext, out = np.r_[g * V, -1.0, 1.0], {}
    for s in range(NS):
        A, B = np.flatnonzero(MASK[s]), np.flatnonzero(MASK[SWAP[s]])
        M = ext[T0[np.ix_([s], A, B)][0]]
        val = [linprog(c, A_ub=-M.T, b_ub=np.full(len(B), -V[s] + 1e-11), A_eq=np.ones((1, len(A))), b_eq=[1.0],
                       method="highs-ds").fun for k in np.eye(len(A)) for c in (k, -k)]
        out[s] = max(-val[2 * k + 1] - val[2 * k] for k in range(len(A)))
    return out


def env_playout(YunEnv, resp, opp, start, games, rng):
    """The pure policy resp against opp in the committed YunEnv: mean score, standard error, share of games truncated."""
    class Fixed:
        def step(self, obs, Amask=None):
            return min(int((rng.random() * cdf[obs, -1] >= cdf[obs]).sum()), NA - 1)
    cdf, env, score, cut = opp.cumsum(1), YunEnv(), np.zeros(games), 0
    np.random.seed(SEED)                                   # YunEnv draws its random starts from numpy's global generator
    for k in range(games):
        obs, _ = env.reset(opponent=Fixed(), train=start is None)
        end = trunc = False
        while not (end or trunc):
            obs, score[k], end, trunc, _ = env.step(int(resp[obs]))
        cut += not end
    return score.mean(), score.std() / games ** 0.5, cut / games


def committed_code(res, bot, trunc_policies):
    """Run the committed game.py and env.py from the pinned commit in a temporary folder."""
    with tempfile.TemporaryDirectory() as tmp:
        tarfile.open(fileobj=io.BytesIO(git("archive", PINNED, "src"))).extractall(tmp, filter="data")
        sys.path.insert(0, tmp)
        try:
            from src.game.game import Game
            from src.game.player import Player
            from src.game.action import ActionType, BaseAction
            from src.model.env import Rule, YunEnv
            assert str(Path(tmp).resolve()) in str(Path(sys.modules["src.game.game"].__file__).resolve())
        finally:
            sys.path.remove(tmp)
        rule = Rule(SMAX, L, 1)
        bad = legal = 0
        for s in range(NS):
            for a in np.flatnonzero(MASK[s]):
                for b in np.flatnonzero(MASK[SWAP[s]]):
                    i, j, over = rule.step(int(OWN[s]), int(OPP[s]), int(a), int(b))
                    legal += 1
                    bad += [i * N + j, LOSS, WIN][over] != T0[s, a, b]
        rng = np.random.default_rng([SEED, 3])
        for name, start in (("random_starts", None), ("from_1_1", START)):
            row = res["2_shipped_bot_regret"]["in_the_projects_truncating_environment"][name]
            m, se, cut = env_playout(YunEnv, trunc_policies[name], bot, start, 20_000, rng)
            z = (m - row["score"]) / (se ** 2 + row["se"] ** 2) ** 0.5
            row["same_policy_in_committed_YunEnv"] = {"games": 20_000, "score": m, "se": se, "share_truncated": cut, "z": z}
            assert abs(z) < 4.5, z
        game = Game([Player("first"), Player("second")], bot_model_file=str(Path(tmp) / BOT))

        def committed(e, acts):
            """Winner (+1 first-listed, -1 second-listed, 0 none) after one real _process_round."""
            game.init_game()
            for k, (pl, a) in enumerate(zip(game.player_list, acts)):
                pl.num_yun = e[k]
                kind, lev = (ActionType.YUN, 1) if a == 0 else (ActionType.ATTACK, a) if a <= L else (ActionType.DEFENCE, a - L)
                pl.add_action(BaseAction(kind, k, [1 - k] if kind == ActionType.ATTACK else [k], lev))
            with contextlib.redirect_stdout(io.StringIO()):
                game._process_round()
            d0, d1 = (pl.dead for pl in game.player_list)
            return int(d1) - int(d0)

        wrong, total, kinds = 0, 0, {}
        for e0 in range(N):
            for e1 in range(N):
                for a in range(NA):
                    for b in range(NA):
                        if (1 <= a <= L and a > e0) or (1 <= b <= L and b > e1):
                            continue
                        total += 1
                        if committed((e0, e1), (a, b)) != winner(a, b):
                            wrong += 1
                            k = f"{NAMES[a]} v {NAMES[b]}"
                            kinds[k] = kinds.get(k, 0) + 1
        who = {1: "first", -1: "second", 0: "none"}
        rows = [f"{NAMES[a]} v {NAMES[b]}: rules say {who[winner(a, b)]}, committed game says {who[committed((3, 3), (a, b))]}"
                for a in range(1, L + 1) for b in range(1, L + 1)]
    for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[m]
    # what the bug alone is worth: same rules, but any clash of unequal attacks goes to the first-listed player
    TB = table(lambda a, b: 1 if 1 <= a <= L and 1 <= b <= L and a != b else winner(a, b))
    V, x, y, _ = solve(1.0, TB, symmetric=False)
    hi, lo = best_response(y, 1.0, TB)[0], -best_response(x, 1.0, TB, seat=1)[0][SWAP]
    V9 = solve(0.9, TB, symmetric=False)
    hi9, lo9 = best_response(V9[2], 0.9, TB)[0], -best_response(V9[1], 0.9, TB, seat=1)[0][SWAP]
    assert max((hi - lo).max(), (hi9 - lo9).max()) < 1e-7
    res["6_seat_order_bug"] = {
        "scope": "The winner counts are for the committed game.py. The values are for the cap-5 model with this bug added; "
                 "they are not values of the playable game, which has no cap, starts at 0 energy, allows any Defend level "
                 "at any time and limits consecutive defences.",
        "attack_clashes_both_at_3_energy": rows, "joint_actions_checked": total, "wrong_winner": wrong,
        "wrong_by_pair": kinds,
        "value_to_first_player_from_1_1_with_this_bug_only_cap_5": {
            "g=1": V[START], "g=0.9": V9[0][START]}, "fair_value": 0.0,
        "value_bracket_width_worst_state": float(max((hi - lo).max(), (hi9 - lo9).max()))}
    res["checks"]["my_rules_vs_committed_Rule_step"] = f"{bad} mismatches in {legal} legal joint actions"
    assert bad == 0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return 0.0 if o == 0 else float(f"{o:.2e}") if abs(o) < 1e-6 else round(float(o), 6)
    return o.item() if isinstance(o, np.generic) else o


def main():
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)
    res = {"about": f"Audit of commit {PINNED[:7]}; cap {SMAX}, {L} levels; seed {SEED}. See the script's docstring.",
           "checks": {"versions": f"numpy {np.__version__}, scipy {scipy.__version__}"}}
    bot, where = load_bot()

    # 1 and 2: exact values, bot regret, playouts
    sol = {}
    for g in (1.0, 0.9):
        V, x, _, it = solve(g)
        up = best_response(x, g)[0]                        # V <= up, and by symmetry V >= -up[SWAP]
        width = float(abs(up + up[SWAP]).max())
        assert width < 1e-7, width
        sol[g] = V, x
        res.setdefault("1_exact_value_table", {})[f"g={g:g}"] = {
            "V[own][opponent]": V.reshape(N, N), "bracket_width_worst_state": width, "shapley_iterations": it,
            "policy_at_1_1_C_A1_D1": x[START][[0, 1, 4]]}
    for g in (1.0, 0.9):
        w = optimal_width(g, sol[g][0])
        res["1_exact_value_table"][f"g={g:g}"]["states_where_stage_optimal_play_is_not_unique"] = \
            {st(s): z for s, z in w.items() if z > 1e-6}
    say("exact values done")

    rng, out = np.random.default_rng(SEED), {}
    for g in (1.0, 0.9):
        v, pol = best_response(bot, g)
        reg = v - sol[g][0]
        m, se, un = playout(pol, bot, START, 400_000, g, rng)
        mc = np.array([playout(pol, bot, s, 40_000, g, rng) for s in range(NS)])
        z = (mc[:, 0] - v) / np.maximum(mc[:, 1], 1e-12)
        z = z[mc[:, 1] > 0]
        w = int(reg.argmax())
        out[f"g={g:g}"] = {
            **summary(reg), "best_response_move_at_1_1": NAMES[pol[START]],
            "playout_from_1_1": {"games": 400_000, "mean": m, "se": se, "z": (m - v[START]) / se},
            "playout_mean_regret_36_starts": (mc[:, 0] - sol[g][0]).mean(),
            "playout_mean_regret_se": float((mc[:, 1] ** 2).sum() ** 0.5 / NS),
            "playout_worst_state_regret": mc[w, 0] - sol[g][0][w], "playout_worst_state_se": mc[w, 1],
            "largest_abs_z_36_starts": float(abs(z).max()), "unfinished_games": int(un + mc[:, 2].sum())}
        uni = MASK / MASK.sum(1, keepdims=True)
        out[f"g={g:g}"]["for_scale_uniform_random_play"] = summary(best_response(uni, g)[0] - sol[g][0])
        assert un == 0 and abs(z).max() < 4.5
    res["2_shipped_bot_regret"] = {"policy_file_from": where, **out}
    # negative control: a wrong rule in the table (Defend k also stops lower attacks) must be caught by the playouts
    TW = table(lambda a, b: 0 if (1 <= a <= L and b > L and b - L >= a) or (1 <= b <= L and a > L and a - L >= b)
               else winner(a, b))
    v, pol = best_response(bot, 1.0, TW)
    m, se, _ = playout(pol, bot, START, 100_000, 1.0, np.random.default_rng([SEED, 1]))
    res["2_shipped_bot_regret"]["negative_control_wrong_rule_in_table"] = {
        "claimed_from_1_1": v[START], "playout": m, "se": se, "abs_z": abs(m - v[START]) / se}
    assert abs(m - v[START]) / se > 10
    # the project's own setting: undiscounted, stopped on a repeated state or after 20 rounds
    rng, trunc_policies = np.random.default_rng([SEED, 2]), {}
    box = {"what": "Score of memoryless responders to the bot in the project's stopping rule, undiscounted. The game is fair "
                   "from these starts, so a score is a LOWER bound on the bot's regret there. 'chosen' is the best of the "
                   "exact best responses for several discounts, picked on one sample and scored on a fresh one."}
    for name, start in (("random_starts", None), ("from_1_1", START)):
        cand = {h: best_response(bot, h)[1] for h in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)}
        first = {h: playout(q, bot, start, 100_000, 1.0, rng, True)[0] for h, q in cand.items()}
        h = max(first, key=first.get)
        fresh = {k: playout(cand[k], bot, start, 400_000, 1.0, rng, True) for k in (h, 0.9, 1.0)}
        trunc_policies[name] = cand[h]
        box[name] = {"chosen_discount": h, "score": fresh[h][0], "se": fresh[h][1], "share_truncated": fresh[h][2],
                     **{f"responder_for_g={k:g}": {"score": fresh[k][0], "se": fresh[k][1], "share_truncated": fresh[k][2]}
                        for k in (1.0, 0.9)}}
    res["2_shipped_bot_regret"]["in_the_projects_truncating_environment"] = box
    res["2_shipped_bot_regret"]["projects_published_number"] = {
        "value": "0.037 +- 0.038",
        "not_the_same_quantity": "Mean of max(payoff, 0) over the project's own population, undiscounted, from uniformly random "
                                 "starts, in an environment that stops on a repeated state or after 20 rounds, reported "
                                 "over 3 runs. It is not a best-response gap, and it was probably not measured on this policy file.",
        "closest_numbers_here": "mean_36_states (same start distribution) and in_the_projects_truncating_environment; "
                                "not from_1_1."}
    say("bot regret and playouts done")

    # 3: discounted-optimal policy judged undiscounted
    rows = []
    for g in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999, 1.0):
        Vg, x = sol[g] if g in sol else solve(g)[:2]
        reg = best_response(x, 1.0)[0] - sol[1.0][0]
        rows.append({"trained_at": g, **summary(np.where(abs(reg) < 1e-9, 0, reg)),
                     "from_1_1_over_1_minus_g": reg[START] / (1 - g) if g < 1 else None,
                     "largest_spread_of_stage_optimal_probabilities": max(optimal_width(g, Vg).values())})
        if g == 1:
            rows[-1]["worst_state_responder_view"] = None
    res["3_discounted_optimum_judged_undiscounted"] = rows
    say("discount sweep done")

    # 4 and 5: PSRO against double oracle, and the population metric
    res["4_psro_vs_double_oracle"], worst_mix, runs, again = {}, 0.0, {}, {}
    for g, seeds in ((0.9, 5), (0.99, 3)):
        Vg = sol[g][0] if g in sol else solve(g)[0]
        rows = []
        for sd in range(seeds):
            r = psro(sd, g, Vg)
            others = [psro(sd, g, Vg, path=k) for k in (1, 2, 3)]
            again.setdefault(g, []).extend([r, *others])
            do, used = double_oracle(sd, g, Vg)
            worst_mix = max(worst_mix, *(max(q["mix"]) for q in [r, *others]))
            runs[g, sd] = r
            last = r["curve"][-1]
            rows.append({
                "seed": sd,
                "psro_stalls_at_iteration": r["iters"] if r["stuck"] else None, "psro_escapes_by_retry": r["escapes"],
                "at_stall_meta_nash_spread": r["width"], "at_stall_tied_best_responses": r["ties"],
                "psro_final_regret_1_1": last[START], "psro_final_regret_mean": last.mean(), "psro_final_regret_worst": last.max(),
                "psro_final_project_metric_noise_free": r["avg"][-1],
                "iterations_where_meta_nash_weights_were_seen_not_unique": r["forks"],
                "iterations_with_tied_best_responses": r["tied"],
                "random_tie_breaking_same_first_policy": [
                    {"stalls_at": q["iters"] if q["stuck"] else None, "regret_1_1": q["curve"][-1][START],
                     "regret_mean": q["curve"][-1].mean()} for q in others],
                "double_oracle_iterations": len(do), "double_oracle_final_regret_worst": do[-1].max(),
                "double_oracle_regret_1_1_by_iteration": [c[START] for c in do],
                "double_oracle_state_actions_used": f"{used} of {int(MASK.sum())}"})
            say(f"g={g} seed {sd}: PSRO stopped at {r['iters']} (stalled={r['stuck']}), mean regret {last.mean():.3f}; "
                f"double oracle solved in {len(do)}")
        res["4_psro_vs_double_oracle"][f"g={g:g}"] = rows
    res["4_psro_vs_double_oracle"]["all_runs"] = {"note": "The stall is the robust finding. Where it happens and the "
        "regret there depend on how ties are broken along the way; the ranges below are over the runs made here, not bounds.", **{
        f"g={g:g}": {"runs": len(q), "stalled": sum(z["stuck"] for z in q),
                     "stall_iteration_range": [min(z["iters"] for z in q), max(z["iters"] for z in q)],
                     **{f"final_regret_{n}_range": [min(f(z["curve"][-1]) for z in q), max(f(z["curve"][-1]) for z in q)]
                        for n, f in (("1_1", lambda c: c[START]), ("mean", np.mean))}} for g, q in again.items()}}
    say("PSRO done")
    r, rows = runs[0.9, 0], []
    for it in (1, 2, 5, 10, 15, 20):
        if it in r["snaps"]:
            val, sup = mixture_exploitability(*r["snaps"][it], 0.9)
            rows.append({"iteration": it, "population_metric_of_mixture": r["mix"][it - 1], "members_in_mixture": sup,
                         "true_exploitability_of_mixture_1_1": val,
                         "regret_of_state_average_1_1": r["curve"][it - 1][START]})
    ends = []
    for (g, sd), q in runs.items():
        val, sup = mixture_exploitability(*q["snaps"][q["iters"]], g)
        ends.append({"g": g, "seed": sd, "iteration": q["iters"], "members_in_mixture": sup,
                     "population_metric_of_mixture": q["mix"][-1], "true_exploitability_of_mixture_1_1": val})
    every = [q for v in again.values() for q in v]
    res["5_population_metric_of_the_true_meta_nash_mixture"] = {
        "scope": "The zero is a statement about the true mixture (one member drawn per game) scored with the same payoff matrix. "
                 "train.py does not log this. It scores the state-by-state averaged policy with sampled games, and that "
                 "metric is not zero by construction; see averaged_policy_metric_noise_free.",
        "proof": "Meta-Nash weights p satisfy (R p)_i <= 0 for every member i, because R is antisymmetric and the meta-game has "
                 "value 0. So mean_i max((R p)_i, 0) = 0 whatever the members are.",
        "largest_value_over_every_iteration_of_every_run": worst_mix,
        "runs_covered": len(every), "iterations_covered": sum(len(q["mix"]) for q in every),
        "averaged_policy_metric_noise_free": {
            "at_the_stall_range": [min(q["avg"][-1] for q in every), max(q["avg"][-1] for q in every)],
            "largest_at_any_iteration": max(max(q["avg"]) for q in every)},
        "true_exploitability_of_the_mixture_at_the_stall_of_each_first_path_run": ends,
        "g=0.9_seed_0": rows}
    assert worst_mix < 1e-8
    say("mixture exploitability done")

    committed_code(res, bot, trunc_policies)
    say("committed game.py done")
    res["checks"]["best_responses_certified"] = CERT["n"]
    res["checks"]["worst_certificate_residual"] = CERT["worst_residual"]
    res = clean(json.loads(json.dumps(res, default=lambda o: o.tolist())))
    text = json.dumps(res, indent=1)
    import re
    text = re.sub(r"\[\s+((?:-?[\d.e+-]+,\s+)*-?[\d.e+-]+)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)
    (HERE / "reproduce_audit_results.json").write_text(text + "\n")
    print(text)
    say("written")


if __name__ == "__main__":
    main()
