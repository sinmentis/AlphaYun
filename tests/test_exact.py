import itertools

import numpy as np
import pytest

from src.model.checkpoint import Strategy, load_model, save_model, save_solution
from src.model.env import Rule
from src.model.exact import EPS, Table, Unsettled, _action_model, best_response, evaluate, exploitability, outside, \
    solve, solve_on_boxes, sure_wins
from src.model.limit import LAWS, law_name, limit_law, play_outside
from src.model.stage import solve_stage, solve_stages
from src.model.train import double_oracle
from rules import Reference, random_rule


def random_policy(table, rng, pure=False):
    p = rng.random(table.legal.shape) * table.legal
    if pure:
        return np.eye(p.shape[1])[p.argmax(1)]
    return p / p.sum(1, keepdims=True)


@pytest.fixture(scope="module")
def original():
    table = Table(Rule(5, 3, 1))
    return table, solve(table)


def test_stage_game():
    value, x = solve_stage(np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]]))
    assert value == pytest.approx(0, abs=1e-12) and x == pytest.approx([1 / 3] * 3)
    value, x = solve_stage(np.array([[3., 1], [0, 2]]))
    assert value == pytest.approx(1.5) and x == pytest.approx([.5, .5])
    rng = np.random.default_rng(0)
    for _ in range(50):
        M = rng.normal(size=(5, 4))
        value, x = solve_stage(M)
        dual, y = solve_stage(-M.T)
        assert value == pytest.approx(-dual, abs=1e-9)
        assert (x @ M).min() == pytest.approx((M @ y).max(), abs=1e-9)


def test_many_stage_games_at_once():
    """against the LP, with missing actions, ties and nearly equal entries"""
    rng = np.random.default_rng(1)
    M = rng.uniform(-1, 1, (400, 7, 5))
    M = np.where(rng.random(M.shape) < .4, np.sign(M), M)
    M[200:] = np.where(rng.random((200, 7, 5)) < .5, 1, 1 - 1e-9 * rng.random((200, 7, 5)))
    M[300:] *= np.where(rng.random((100, 7, 5)) < .5, 1, -1)
    rows, columns = rng.random((400, 7)) < .7, rng.random((400, 5)) < .7
    rows[:, 0] = columns[:, 0] = True
    lower, upper, x, y = solve_stages(M, rows, columns)
    assert (upper - lower).max() < 1e-9 and (upper - lower).min() > -1e-12
    assert not x[~rows].any() and not y[~columns].any()
    for g in range(400):
        stage = M[g][np.ix_(rows[g], columns[g])]
        assert solve_stage(stage)[0] == pytest.approx(lower[g], abs=2e-9)
        assert (x[g, rows[g]] @ stage).min() == pytest.approx(lower[g], abs=1e-12)
        assert (stage @ y[g, columns[g]]).max() == pytest.approx(upper[g], abs=1e-12)


def test_original_game_value(original):
    table, solution = original
    encode = table.rule.encode_state
    assert solution.value[encode(1, 0)] == pytest.approx(0.6237278564, abs=1e-9)
    assert solution.value == pytest.approx(-solution.value[table.swap], abs=1e-12)
    assert exploitability(table, solution.policy).max() < 1e-9
    # the policy really earns the value against itself
    assert evaluate(table, solution.policy, solution.policy) == pytest.approx(solution.value, abs=1e-9)


def test_old_bot_regret(old_bot):
    table, policy = old_bot
    start = table.rule.encode_state(1, 1)
    value, response = best_response(table, policy)
    assert value[start] == pytest.approx(0.4828, abs=5e-5)
    assert value.mean() == pytest.approx(0.2650, abs=5e-5)
    assert exploitability(table, policy)[start] == pytest.approx(value[start])
    assert evaluate(table, response, policy) == pytest.approx(value, abs=1e-10)
    assert best_response(table, policy, gamma=0.9)[0].mean() == pytest.approx(0.1412, abs=5e-5)


def test_discounted_equilibrium_is_exploitable_without_discount():
    table = Table(Rule(5, 3, 1))
    policy = solve(table, gamma=0.9).policy
    assert exploitability(table, policy, gamma=0.9).max() < 1e-9
    assert exploitability(table, policy)[table.rule.encode_state(1, 1)] == pytest.approx(0.3788, abs=5e-5)


@pytest.mark.parametrize("rule", [Rule(2, 1), Rule(1, 1, 0, max_defence=1)], ids=str)
@pytest.mark.parametrize("gamma", [1.0, 0.8])
def test_best_response_against_enumeration(rule, gamma):
    table = Table(rule)
    rng = np.random.default_rng(1)
    choices = [np.flatnonzero(row) for row in table.legal]
    responses = [np.eye(rule.n_max_actions)[list(a)] for a in itertools.product(*choices)]
    for pure in (False, True, True):
        policy = random_policy(table, rng, pure)
        best = np.max([evaluate(table, response, policy, gamma) for response in responses], axis=0)
        assert best_response(table, policy, gamma)[0] == pytest.approx(best, abs=1e-10)


def one_state_table(outcomes):
    """outcomes[own action][opponent's action]: 0 the game goes on, 1 loss, 2 win"""
    table = Table.__new__(Table)
    table.rule = table.real_rule = Rule()
    table.n, table.swap, table.symmetric = 1, np.zeros(1, int), False
    table.legal, table.legal2 = np.ones((1, len(outcomes)), bool), np.ones((1, len(outcomes[0])), bool)
    table.next_state = np.array([outcomes])
    return table


def test_best_response_prefers_endless_play_to_losing():
    """
    One state, action 0 loses, action 1 stays forever (worth 0). Starting from action 0 both
    actions look equally bad, and plain policy iteration would stop at the value -1.
    """
    value, response = best_response(one_state_table([[1, 1], [0, 0]]), [[1, 0]], start=[0])
    assert value.tolist() == [0] and response[0].tolist() == [0, 1]


def test_best_response_does_not_depend_on_the_start():
    table = Table(Rule(2, 2, 1))
    rng = np.random.default_rng(2)
    for _ in range(100):
        policy = random_policy(table, rng, pure=True)
        value, _ = best_response(table, policy)
        start = random_policy(table, rng, pure=True).argmax(1)
        assert best_response(table, policy, start=start)[0] == pytest.approx(value, abs=1e-10)


def test_illegal_policies_are_rejected():
    table = Table(Rule(2, 2, 1))
    with pytest.raises(ValueError):
        exploitability(table, np.full((9, 5), 0.2))
    with pytest.raises(ValueError):
        exploitability(table, np.full((9, 5), np.nan))


def random_tiny_policy(table, rng, tiny):
    """most entries are scaled down by the factor tiny"""
    p = rng.random(table.legal.shape) * table.legal
    p = np.where(rng.random(p.shape) < 0.7, p * tiny, p)
    return p / p.sum(1, keepdims=True)


@pytest.mark.parametrize("tiny", [1e-15, 1e-12, 1e-9, 1e-6])
def test_tiny_probabilities_give_a_number_or_an_error(tiny):
    """entries near 1e-15 used to make the linear system singular and the result NaN"""
    table = Table(Rule(5, 3, 1))
    answered = 0
    for seed in range(60):
        policy = random_tiny_policy(table, np.random.default_rng(seed), tiny)
        try:
            value, response = best_response(table, policy)
            again = evaluate(table, response, policy)
        except ArithmeticError:
            continue
        answered += 1
        assert np.isfinite(value).all() and np.abs(value).max() < 1 + 1e-7
        assert again == pytest.approx(value, abs=1e-7)
    assert answered > 30


def test_small_gains_that_add_up_are_found():
    """action 1 gains only 8e-12 per round over action 0, but the game lasts a million rounds"""
    policy = [[1 - 1e-6 - 4e-12, 5e-7, 5e-7, 4e-12]]
    assert 8e-12 < EPS
    table = one_state_table([[0, 2, 1, 1], [0, 2, 1, 2]])
    value, response = best_response(table, policy, start=[0])
    assert response[0].tolist() == [0, 1]
    assert value[0] == pytest.approx(4e-6, abs=1e-8)


def test_hopelessly_long_games_are_refused():
    """this game ends with probability 5e-12 per round, too little for a reliable result"""
    table = one_state_table([[0, 1, 2], [0, 1, 2]])
    with pytest.raises(ArithmeticError):
        best_response(table, [[1 - 5e-12, 1e-12, 4e-12]])


def test_certain_wins_are_found_however_long_they_take():
    """player 1 can wait for a mistake that has probability 1e-13 per round, or gamble at once"""
    table = one_state_table([[0, 2], [1, 2]])
    value, response = best_response(table, [[1 - 1e-13, 1e-13]], start=[1])
    assert value[0] == 1 and response[0].tolist() == [1, 0]


@pytest.mark.parametrize("rule", [Rule(3, 3, 0, max_defence=4), Rule(4, 2, 0, max_defence=1),
                                  Rule(8, 2, 1), Rule(2, 3, 1)], ids=str)
def test_solver_on_other_rules(rule):
    table = Table(rule)
    assert exploitability(table, solve(table).policy).max() < 1e-9


def test_shipped_bot(shipped):
    table, model = shipped
    rule = table.rule
    assert (rule.n_max_energy, rule.level, rule.init_energy, rule.max_defence) == (8, 3, 0, 4)
    assert np.abs(exploitability(table, model["nash"])).max() < 1e-9
    # what the limit is worth: at (1,1) the opponent has used all four defences
    value = evaluate(table, model["nash"], model["nash"])
    assert value == pytest.approx(model["value"], abs=1e-9)
    assert value[rule.encode_state(1, 1, 0, 4)] == pytest.approx(0.2955, abs=1e-4)


def test_shipped_bot_error_bound(shipped):
    """
    No action of a responder gains more than `gain` in one round over the computed value, and
    no response makes the game last longer than `rounds` on average. So a best response wins
    at most gain * rounds more than computed.
    """
    table, model = shipped
    n, nA = table.legal.shape
    P, r, end = _action_model(table, table.check_policy(model["nash"])[table.swap])
    value, _ = best_response(table, model["nash"])
    gain = (np.where(table.legal, r + (P @ value).reshape(n, nA), -np.inf).max(1) - value).max()
    # value iteration from 0 is right here: the rewards (1 per round) are positive
    rounds = np.zeros(n)
    for _ in range(5000):
        rounds, last = np.where(table.legal, 1 + (P @ rounds).reshape(n, nA), 0).max(1), rounds
    assert (rounds - last).max() < 1e-9 and rounds.max() < 50
    assert exploitability(table, model["nash"]).max() + max(gain, 0) * rounds.max() < 1e-9


def test_ignoring_the_defence_limit_is_costly(shipped, original):
    table, _ = shipped
    free, solution = original
    policy = np.zeros(table.legal.shape)
    for s in range(table.n):
        s1, s2, k1, _ = table.rule.decode_state(s)
        policy[s] = solution.policy[free.rule.encode_state(min(s1, 5), min(s2, 5))]
        policy[s, 0] += policy[s, ~table.legal[s]].sum()  # a forbidden defence became a charge
        policy[s, ~table.legal[s]] = 0
    assert exploitability(table, policy)[table.rule.encode_state(0, 0)] == pytest.approx(0.178, abs=1e-3)


def test_random_rules_are_solved_with_a_certificate():
    """
    Value and policies of many rules, symmetric or not, with free and costly defences. The
    bounds are checked with functions that know nothing about how they were found.
    """
    good = 0
    for seed in range(120):
        rule = random_rule(seed)
        table = Table(rule)
        solution = solve(table)  # raises if the bounds do not meet
        assert solution.gap.max() < 1e-7 and solution.gap.min() > -1e-7
        v1 = best_response(rule, solution.policy2)[0]  # what player 1 can get against policy2
        v2 = best_response(rule.mirror, solution.policy)[0]
        assert v1 == pytest.approx(solution.conceded, abs=1e-8)
        assert -v2[table.swap] == pytest.approx(solution.secured, abs=1e-8)
        assert (-v2[table.swap] <= solution.value + 1e-7).all() and (v1 >= solution.value - 1e-7).all()
        # the bounds from the policies do not use sure_wins, so they can refute it
        assert (v1[sure_wins(table)] > 1 - 1e-7).all()
        good += solution.exploitability.max() < 1e-4
        if solution.exploitability.max() < 1e-9:
            value = evaluate(rule, solution.policy, solution.policy2)
            assert value == pytest.approx(solution.value, abs=1e-8)
    assert good >= 110  # in the others a win is certain only in the limit, see the next test


def test_value_that_no_policy_attains():
    """
    Player 1 defends for free, player 2 pays 2. At (1,1) player 1 attacks and very rarely defends.
    Whatever player 2 does he wins with probability above 1-eps for every eps, but not 1.
    """
    rule = Rule(4, init_energy=0, attack_cost=(1, 3), player2=dict(defence_cost=2))
    solution = solve(rule)
    for energy in (0, 1):
        s = rule.encode_state(energy, energy)
        assert min(solution.lower[s], solution.upper[s]) > 1 - 1e-12
        assert 0.999 < solution.secured[s] < 1


def test_value_among_many_solutions():
    """
    research/PROOFS.md, Proposition 8: with costly defences the equation of one round has many
    solutions, for example with any value at (0,0) and (1,1), where both can keep the game going.
    """
    rule = Rule(12, init_energy=0, attack_cost=(1, 3), defence_cost=1)
    table = Table(rule)
    solution = solve(table)
    known = [rule.encode_state(0, 0), rule.encode_state(1, 1)]
    assert solution.value[known] == pytest.approx([0, 0]) and solution.gap.max() < 1e-7
    V = np.ones(table.n)
    for _ in range(300):
        V, last = solve_stages(np.r_[V, -1, 1, 0][table.next_state], table.legal, table.legal2)[0], V
    assert np.abs(V - last).max() < 1e-6 and V[known].tolist() == [1, 1]  # also a solution, but not the value


def reference_bounds(rule, rounds, gamma=1.0):
    """bounds that hold for every solution of the equation, from the second implementation of the rules"""
    game = Reference(rule)
    states = [tuple(zip(rule.decode_state(s)[:2], rule.decode_state(s)[2:])) for s in range(rule.n_states)]
    index = {state: s for s, state in enumerate(states)}
    stages = []
    for state in states:
        rows, columns = list(game.legal(state, 0)), list(game.legal(state, 1))
        plays = [[game.play(state, (a, b)) for b in columns] for a in rows]
        stages.append(np.array([[index[t] if w is None else -1 - w for t, w in row] for row in plays]))
    low, high = -np.ones(len(states)), np.ones(len(states))
    for _ in range(rounds):  # index -1 is a win of player 1, -2 a loss
        low, high = [np.array([solve_stage(np.r_[gamma * V, -1, 1][M])[0] for M in stages]) for V in (low, high)]
    return low, high


@pytest.mark.parametrize("seed", [3, 4, 9, 10, 14, 33])
def test_values_against_reference(seed):
    """two independent implementations of the rules and of the solution"""
    rule = random_rule(seed, cap=(2, 4))
    low, high = reference_bounds(rule, 25)
    value = solve(rule).value
    assert (low - 1e-7 < value).all() and (value < high + 1e-7).all()
    low, high = reference_bounds(rule, 25, gamma=0.5)
    assert solve(rule, gamma=0.5).value == pytest.approx((low + high) / 2, abs=1e-6)


def test_exchanging_the_players():
    for seed in range(12):
        rule = random_rule(seed, symmetric=False)
        table = Table(rule)
        assert solve(rule).value == pytest.approx(-solve(rule.mirror).value[table.swap], abs=1e-7)
        assert (table.mirror.next_state == Table(rule.mirror).next_state)[table.mirror.legal].any()
    rule = Rule(4, 3, 0, 2)  # the same rule for both, but solved without using that
    table = Table(rule)
    value = solve(table).value
    table.symmetric = False
    assert solve(table).value == pytest.approx(value, abs=1e-8)


def test_better_settings_help():
    start = lambda **player2: solve(rule := Rule(6, 3, 0, 2, player2=player2)).value[rule.encode_state(*rule.start)]
    assert start() == 0
    assert start(max_defence=1) > 1e-3 and start(attack_cost=(1, 2, 4)) > 1e-3 and start(defence_cost=1) > 1e-3
    assert start(max_defence=None) < -1e-3 and start(charge=2) < -1e-3 and start(init_energy=1) < -1e-3


def test_without_energy_cap():
    rule = Rule(None, 3, 1)
    solution = solve(rule)
    big = Rule(25, 3, 1)
    value = solve(big).value
    s, t = solution.rule.encode_state(*rule.start), big.encode_state(*rule.start)
    assert solution.gap[s] < 1e-6 and value[t] == pytest.approx(solution.value[s], abs=1e-6)
    # the bounds hold for all states of the box, also where they are wide
    s1, s2, *_ = solution.rule.decode_state(np.arange(solution.rule.n_states))
    exact = value[big.encode_state(s1, s2)]
    near = s1 + s2 <= 8  # further out a cap of 25 may matter
    assert (solution.lower - 1e-7 <= exact)[near].all() and (exact <= solution.upper + 1e-7)[near].all()
    # other states on request
    wide = solve(rule, states=[(1, 0, 0, 0), (0, 3, 0, 0)])
    assert max(wide.gap[wide.rule.encode_state(1, 0)], wide.gap[wide.rule.encode_state(0, 3)]) < 1e-6


def test_random_rules_without_energy_cap():
    """the guarantee of the policies, checked against best responses that may leave the box"""
    settled = 0
    for seed in range(20):
        settings = random_rule(seed).to_dict()
        settings["n_max_energy"] = None
        if "player2" in settings and seed % 3:
            settings["player2"]["n_max_energy"] = None
        rule = Rule(**settings)
        solution = solve(rule, strict=False, max_states=600)
        s = solution.rule.encode_state(*rule.start)
        assert -1 <= solution.lower[s] <= solution.upper[s] + 1e-7 <= 1 + 2e-7
        settled += solution.gap[s] < 1e-6
        if solution.boxed:
            box = [n - 1 for n in solution.rule.shape[:2]]
            assert exploitability(rule, solution.policy, solution.policy2, box=box)[s] \
                == pytest.approx(solution.exploitability[s], abs=1e-7)
            # the same policy loses no more if the opponent may go far beyond the box
            v = best_response(Table(rule, box).mirror, solution.policy)[0]
            assert -v[Table(rule, box).swap][s] == pytest.approx(solution.secured[s], abs=1e-7)
    assert settled >= 17


RACE = dict(init_energy=0, attack_cost=(1,), defence_cost=1, player2=dict(attack_cost=(5,), defence_cost=1))


@pytest.mark.parametrize("gamma", [.5, .9])
def test_discount_without_energy_cap(gamma):
    """
    At (8,4) and (6,3) player 1 wins by attacking until the opponent has paid for all his 4 or 3
    answers. That takes as many rounds, so the win is worth gamma^4 and gamma^3, not 1.
    """
    rule = Rule(None, **RACE)
    for state, answers in (((8, 4, 0, 0), 4), ((6, 3, 0, 0), 3), ((12, 4, 0, 0), 4)):
        assert outside(rule, np.array(state), gamma) == pytest.approx(gamma ** answers)
        for rule1, state1, sign in ((rule, state, 1), (rule.mirror, swap(state), -1)):
            solution = solve(rule1, gamma, states=[state1])
            assert solution.value[solution.rule.encode_state(*state1)] == pytest.approx(sign * gamma ** answers, abs=1e-7)


def swap(state):
    return state[1], state[0], state[3], state[2]


def test_random_rules_with_discount_and_no_cap():
    """the bounds of every state of the box against the same rule with a cap that is hardly ever reached"""
    for seed in range(12):
        settings = random_rule(seed).to_dict()
        settings["n_max_energy"] = None
        settings["max_defence"] = settings["max_defence"] and 1
        if "player2" in settings:
            settings["player2"].update(n_max_energy=None, max_defence=None)
        rule, cap, gamma = Rule(**settings), 24, .5
        solution = solve(rule, gamma, strict=False, max_states=400)
        box = [n - 1 for n in solution.rule.shape[:2]]
        assert exploitability(rule, solution.policy, solution.policy2, gamma, box) \
            == pytest.approx(solution.exploitability, abs=1e-8)
        big = rule.capped(cap)
        value = solve(big, gamma).value
        state = solution.rule.decode_state(np.arange(solution.rule.n_states))
        exact = value[big.encode_state(*state)]
        # the cap matters only after so many rounds of charging, for at most 2 in value
        error = 1e-7 + 2 * gamma ** ((cap - np.maximum(*state[:2])) // max(p["charge"] for p in rule.players))
        assert (solution.lower <= exact + error).all() and (exact <= solution.upper + error).all()


def test_box_needs_the_right_discount():
    table = Table(Rule(None, 2, 0), (4, 4))
    with pytest.raises(ValueError, match="discount"):
        solve(table, gamma=.9)
    assert solve(Table(Rule(None, 2, 0), (4, 4), .9), .9).gap.max() < 1e-9


@pytest.mark.parametrize("gamma", [.9, .99])
def test_discounted_games_always_settle(gamma):
    """here the Newton steps alone stopped at a gap of 7e-3 and more"""
    assert solve(Rule(45, **RACE), gamma).gap.max() < 1e-9


def test_many_states_are_solved_as_a_whole():
    """no number of allowed defences is special: these limits lie on both sides of an earlier threshold"""
    for limit in (14, 15):
        solution = solve(Rule(8, 3, 0, limit))
        assert not solution.boxed and solution.exploitability.max() < 1e-9


def test_max_states_is_respected():
    rule = Rule(8, 3, 0, 6)
    solution = solve(rule, max_states=rule.n_states - 1, strict=False)
    assert solution.boxed and solution.rule.n_states < rule.n_states
    assert not solve(rule, max_states=rule.n_states).boxed
    with pytest.raises(ValueError, match="max_states=2000"):
        solve(Rule(8, 3, 0, 40), max_states=2000)
    # room for the box grows with the number of defences allowed
    solution = solve(Rule(None, 3, 0, 12))
    assert solution.gap[solution.rule.encode_state(0, 0)] < 1e-6


def test_tolerance_is_respected():
    rule = Rule(3, 3, 0, 6)
    gap = solve(rule).gap.max()
    assert gap > 0
    for solver in (solve, solve_on_boxes):
        with pytest.raises(Unsettled):
            solver(rule, tol=gap / 2)


def test_unsettled_values_are_reported():
    """only player 1 can defend against everything for free; the bounds do not meet in any box we can solve"""
    rule = Rule(None, 3, 1, cover=True, player2=dict(cover=False))
    with pytest.raises(Unsettled) as e:
        solve(rule, max_states=200)
    s = e.value.solution.rule.encode_state(1, 1)
    assert 0.4 < e.value.solution.lower[s] < 0.5 and e.value.solution.upper[s] > 0.999
    assert solve(rule, max_states=200, strict=False).gap[s] > 0.5


def test_draw_without_energy_cap():
    """nobody can be forced to lose if free defences stop everything, for energies of any size"""
    for rule in (Rule(None, 1, 0), Rule(None, 3, 2, cover=True)):
        solution = solve(rule)
        assert np.abs(solution.value[solution.rule.encode_state(*rule.start)]) < 1e-9
        assert outside(rule, (np.array([100]), np.array([1]))).tolist() == [0]
    costly = Rule(None, 2, 0, defence_cost=1)
    assert outside(costly, (np.array([100, 9]), np.array([3, 9]))).tolist() == [1, -1]


def test_large_finite_cap_is_solved_on_a_box():
    rule = Rule(1000, 3, 0, 4)
    solution = solve(rule)
    assert solution.boxed and solution.rule.n_max_energy < 1000
    assert solution.gap[solution.rule.encode_state(0, 0)] < 1e-6


def cost_rule(c1, d1, c2, d2, K1=None, K2=None, cap=None):
    return Rule(cap, init_energy=0, attack_cost=(1, c1), defence_cost=d1, max_defence=K1,
                player2=dict(attack_cost=(1, c2), defence_cost=d2, max_defence=K2))


def test_limit_law_formulas():
    n, m = np.meshgrid(np.arange(40.), np.arange(40.))
    n, m = n[n + m > 0], m[n + m > 0]
    assert limit_law(Rule(8, 3, 0), n, m) == pytest.approx(n / (n + m), abs=1e-12)
    for c1, d1, c2, d2 in ((3, 1, 3, 1), (5, 2, 3, 1), (2, 3, 4, 1), (4, 0, 2, 1)):
        rule = cost_rule(c1, d1, c2, d2)
        A, B = c2 * n - min(d1, c1) * m, c1 * m - min(d2, c2) * n  # Theorem 2
        assert law_name(rule) == "share law"
        with np.errstate(divide="ignore"):  # beyond the ends of the law
            expected = np.clip(A / (A + B), 0, 1)
        assert limit_law(rule, n, m) == pytest.approx(expected, abs=1e-9)
    rule = cost_rule(2, 3, 3, 3)
    assert law_name(rule) == "winner takes all"
    assert limit_law(rule, [3, 1, 2], [2, 2, 3]).tolist() == [1, 0, .5]
    assert law_name(Rule(8, 3, 0, 0)) == "winner takes all"  # no defences at all
    # counter limits, table in research/MECHANISM.md, Section 8
    share = np.array([.2, .3, .4, .5])
    for K, expected in ((1, [0, 0, .2, .5]), (2, [0, .121, .322, .5]), (4, [.073, .244, .379, .5])):
        rule = Rule(8, 3, 0, K)
        assert law_name(rule) == "defence limits"
        assert limit_law(rule, share, 1 - share) == pytest.approx(expected, abs=6e-4)
    assert limit_law(Rule(8, 3, 0, 10 ** 6), share, 1 - share) == pytest.approx(share, abs=1e-5)
    # defences that cover: research/MECHANISM.md, Section 2, example (3,1,3,1)
    for cover1, cover2, expected in ((0, 1, .75), (1, 0, 0), (1, 1, 0)):
        rule = Rule(None, init_energy=0, attack_cost=(1, 3), defence_cost=1, cover=not cover1,
                    player2=dict(cover=not cover2))
        if (cover1, cover2) == (0, 1):  # only player 1 has a weaker attack that is not covered
            rule = Rule(None, init_energy=0, attack_cost=(1, 3), defence_cost=1, cover=True, player2=dict(cover=False))
        elif (cover1, cover2) == (1, 0):
            rule = Rule(None, init_energy=0, attack_cost=(1, 3), defence_cost=1, cover=False, player2=dict(cover=True))
        else:
            rule = Rule(None, init_energy=0, attack_cost=(1, 3), defence_cost=1, cover=True)
        assert law_name(rule) == "replacement law" and limit_law(rule, .4, .6) == pytest.approx(expected)
    # a limit on defences and a missing weaker attack: research/COUNTER_LIMITS.md, Section 8.5
    rule = Rule(None, 1, 0, 1, player2=dict(max_defence=3))  # the law jumps at n/m = (1/2) / (1/4)
    assert law_name(rule) == "replacement law with limits"
    assert limit_law(rule, [1.9, 2, 2.1], 1).tolist() == [0, .5, 1]
    rule = Rule(None, 2, 0, 1, cover=True, player2=dict(cover=False))  # n/m = (2/2) / (2 f(1-P)), f(a) = 1 / (2-a)
    for P in (.2, .5, .8):
        assert limit_law(rule, (1 + P) / 2, 1) == pytest.approx(P)
    odd = Rule(8, 2, 0, attack_cost=(1, 2), defence_cost=(0, 1), cover=True)  # defences that cover at unequal costs
    assert law_name(odd) == "none" and "none" in LAWS and limit_law(odd, 1, 1) is None
    assert all(law_name(r) in LAWS for r in (rule, odd))


@pytest.mark.parametrize("settings", [dict(level=1, max_defence=1), dict(level=2, max_defence=1, cover=True),
                                      dict(level=1, max_defence=1, player2=dict(max_defence=3)),
                                      dict(level=2, max_defence=2, player2=dict(attack_cost=(None, 2)))], ids=str)
def test_law_with_limits_and_a_missing_weaker_attack(settings):
    """away from a jump the solved values move to the law (near one they do so very slowly)"""
    errors = []
    for cap in (12, 36):
        rule = Rule(cap, init_energy=0, **settings)
        value = (1 + solve(rule).value) / 2
        points = [(round(cap * x), cap - round(cap * x)) for x in (.3, .4, .8)]
        errors.append(np.mean([abs(value[rule.encode_state(*s)] - limit_law(rule, *s)) for s in points]))
    assert errors[1] < 0.7 * errors[0] and errors[1] < 0.05


def test_play_outside_follows_the_box_if_a_weaker_attack_is_missing():
    rule = Rule(None, 3, 1, cover=True, defence_cost=1)
    box = rule.capped(5, 5)
    policy = solve(box).policy
    assert (play_outside(rule, policy, box, (9, 7, 0, 0)) == policy[box.encode_state(5, 5)]).all()


@pytest.mark.parametrize("settings", [(3, 0, 3, 0), (3, 1, 2, 0), (2, 3, 4, 1), (3, 1, 3, 1), (3, 0, 2, 1, 2, None),
                                      (2, 0, 2, 0, 1, 1)], ids=str)
def test_limit_law_against_solved_values(settings):
    """the distance to the law on the line s1 + s2 = cap shrinks as the energies grow"""
    errors = []
    for cap in (12, 24):
        rule = cost_rule(*settings, cap=cap)
        value = solve(rule).value
        s1, s2, *_ = rule.decode_state(np.arange(rule.n_states))
        far = s1 + s2 == cap
        errors.append(np.abs((1 + value) / 2 - limit_law(rule, s1, s2))[far].max())
    assert errors[1] < 0.85 * errors[0] and errors[1] < 0.17


def test_strategy_covers_every_state(tmp_path):
    """also states outside the box for which the policy was solved"""
    rng = np.random.default_rng(0)
    for seed, rule in enumerate([Rule(None, 3, 1), cost_rule(3, 1, 4, 2), cost_rule(3, 0, 2, 0, 2, 1),
                                 Rule(None, 1, 0, 2), Rule(None, 3, 1, player2=dict(n_max_energy=5))]):
        save_solution(tmp_path / "m", rule, solve(rule, strict=False))
        loaded, model = load_model(tmp_path / "m")
        assert loaded == rule
        for seat in (0, 1):
            strategy = Strategy(loaded, model, seat)
            view = strategy.rule
            limits = [60 if p["n_max_energy"] is None else p["n_max_energy"] for p in view.players]
            for _ in range(300):
                s1, s2 = [int(rng.integers(0, n + 1)) for n in limits]
                k1, k2 = [int(rng.integers(0, (p["max_defence"] or 0) + 1)) for p in view.players]
                p = strategy((s1, s2, k1, k2))
                assert p.sum() == pytest.approx(1) and (p >= 0).all()
                assert not p[~view.available_actions(s1, s2, k1)].any()


def test_double_oracle_on_other_rules():
    for seed in (0, 2, 7, 12):
        rule = random_rule(seed, cap=(2, 5))
        solution = solve(rule)
        if solution.exploitability.max() < 1e-9:
            result = double_oracle(rule, rng=np.random.default_rng(seed))
            assert result["expl"][-1] < 1e-8 and result["value"] == pytest.approx(solution.value, abs=1e-7)


# 8, 16 and 22 used to get stuck at exploitability 0.5
@pytest.mark.parametrize("seed", [0, 1, 6, 8, 16, 22])
def test_double_oracle(original, seed):
    _, solution = original
    result = double_oracle(Rule(5, 3, 1), rng=np.random.default_rng(seed))
    assert result["expl"][-1] < 1e-8
    assert result["value"] == pytest.approx(solution.value, abs=1e-7)


def test_model_file(tmp_path):
    rule = Rule(2, 2, 0, max_defence=3, defence_cost=(0, 1), player2=dict(cover=True))
    nash = np.random.default_rng(0).random((rule.n_states + 2, 5))
    save_model(tmp_path / "model.bin", rule, nash, expl=[0.5])
    rule2, data = load_model(tmp_path / "model.bin")
    assert rule2 == rule and (data["nash"] == nash).all() and data["expl"] == [0.5]
    # format of files that store four settings of the rule one by one
    np.savez(tmp_path / "four.npz", nash=nash, n_max_energy=2, level=2, init_energy=0, max_defence=-1)
    rule2, data = load_model(tmp_path / "four.npz")
    assert rule2 == Rule(2, 2, 0) and list(data) == ["nash"]
    # format formerly written by train.py
    np.save(tmp_path / "old.npy", {"nash": np.ones((11, 5)), "pi": np.ones((3, 11, 5))})
    rule2, data = load_model(tmp_path / "old.npy", allow_pickle=True)
    assert (rule2.n_max_energy, rule2.level, rule2.max_defence) == (2, 2, None) and data["pi"].shape == (3, 11, 5)
    np.save(tmp_path / "bad.npy", np.ones((10, 5)))
    with pytest.raises(ValueError):
        load_model(tmp_path / "bad.npy")
