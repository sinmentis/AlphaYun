import itertools

import numpy as np
import pytest

from src.model.checkpoint import load_model, save_model
from src.model.env import Rule
from src.model.exact import EPS, Table, _action_model, best_response, evaluate, exploitability, solve, solve_stage
from src.model.train import double_oracle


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
    table.n, table.swap = 1, np.zeros(1, int)
    table.legal = np.ones((1, len(outcomes)), bool)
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
        except ArithmeticError:
            continue
        answered += 1
        assert np.isfinite(value).all() and np.abs(value).max() < 1 + 1e-7
        assert evaluate(table, response, policy) == pytest.approx(value, abs=1e-7)
    assert answered > 40


def test_small_gains_that_add_up_are_found():
    """action 1 gains only 8e-12 per round over action 0, but the game lasts a million rounds"""
    policy = [[1 - 1e-6 - 4e-12, 5e-7, 5e-7, 4e-12]]
    assert 8e-12 < EPS
    table = one_state_table([[0, 2, 1, 1], [0, 2, 1, 2], [1] * 4, [1] * 4])
    value, response = best_response(table, policy, start=[0])
    assert response[0].tolist() == [0, 1, 0, 0]
    assert value[0] == pytest.approx(4e-6, abs=1e-8)


def test_hopelessly_long_games_are_refused():
    """the only way to end this game has probability 5e-12, too little for a reliable result"""
    table = one_state_table([[0, 2], [0, 2]])
    with pytest.raises(ArithmeticError):
        best_response(table, [[1 - 5e-12, 5e-12]])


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
    P, r, end = _action_model(table, table.check_policy(model["nash"]))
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


# 8, 16 and 22 used to get stuck at exploitability 0.5
@pytest.mark.parametrize("seed", [0, 1, 6, 8, 16, 22])
def test_double_oracle(original, seed):
    _, solution = original
    result = double_oracle(Rule(5, 3, 1), rng=np.random.default_rng(seed))
    assert result["expl"][-1] < 1e-8
    assert result["value"] == pytest.approx(solution.value, abs=1e-7)


def test_model_file(tmp_path):
    rule = Rule(2, 2, 0, max_defence=3)
    nash = np.random.default_rng(0).random((rule.n_states + 2, 5))
    save_model(tmp_path / "model.bin", rule, nash, expl=[0.5])
    rule2, data = load_model(tmp_path / "model.bin")
    assert repr(rule2) == repr(rule) and (data["nash"] == nash).all() and data["expl"] == [0.5]
    # format formerly written by train.py
    np.save(tmp_path / "old.npy", {"nash": np.ones((11, 5)), "pi": np.ones((3, 11, 5))})
    rule2, data = load_model(tmp_path / "old.npy", allow_pickle=True)
    assert (rule2.n_max_energy, rule2.level, rule2.max_defence) == (2, 2, None) and data["pi"].shape == (3, 11, 5)
    np.save(tmp_path / "bad.npy", np.ones((10, 5)))
    with pytest.raises(ValueError):
        load_model(tmp_path / "bad.npy")
