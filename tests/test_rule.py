import itertools

import numpy as np
import pytest

from src.model.agent import Agent
from src.model.env import Rule, YunEnv
from rules import Reference, random_rule

RULES = [Rule(5, 3, 1), Rule(3, 2, 0, max_defence=2), Rule(4, 3, 0, max_defence=4)]
RANDOM_RULES = [random_rule(seed) for seed in range(60)]


def states(rule):
    return [rule.decode_state(s) for s in range(rule.n_states)]


def joint_actions(rule):
    return itertools.product(range(rule.n_max_actions), repeat=2)


def swap(state):
    return state[1], state[0], state[3], state[2]


def expected_result(rule, a, b):
    """the rules of the game written down independently: 0 continue, 1 opponent wins, 2 agent wins"""
    kind = lambda x: "C" if x == 0 else "A" if x <= rule.level else "D"
    level = lambda x: 0 if x == 0 else x if x <= rule.level else x - rule.level
    if kind(a) == "A" and kind(b) == "A":
        return 0 if level(a) == level(b) else 2 if level(a) > level(b) else 1
    if kind(a) == "A":
        return 0 if kind(b) == "D" and level(a) == level(b) else 2
    if kind(b) == "A":
        return 0 if kind(a) == "D" and level(a) == level(b) else 1
    return 0


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_state_encoding(rule):
    assert [rule.encode_state(*state) for state in states(rule)] == list(range(rule.n_states))


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_legal_actions(rule):
    for s1, s2, k1, k2 in states(rule):
        may_defend = rule.max_defence is None or k1 < rule.max_defence
        expected = [True] + [s1 >= l for l in range(1, rule.level + 1)] \
            + [may_defend and s2 >= l for l in range(1, rule.level + 1)]
        assert (rule.available_actions(s1, s2, k1) > 0).tolist() == expected


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_transition_on_legal_actions(rule):
    for state in states(rule):
        s1, s2, k1, k2 = state
        for a, b in joint_actions(rule):
            if not (rule.available_actions(s1, s2, k1)[a] and rule.available_actions(s2, s1, k2)[b]):
                continue
            (t1, t2, c1, c2), result = rule.transition(state, a, b)
            assert result == expected_result(rule, a, b)
            for t, s, x in ((t1, s1, a), (t2, s2, b)):
                assert t == min(s + (x == 0) - (x if x <= rule.level else 0), rule.n_max_energy)
                assert t >= 0
            for c, k, x in ((c1, k1, a), (c2, k2, b)):
                assert c == (k + 1 if x > rule.level and rule.max_defence is not None else 0)


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_seat_symmetry_including_illegal_actions(rule):
    for state in states(rule):
        for a, b in joint_actions(rule):
            next1, result1 = rule.transition(state, a, b)
            next2, result2 = rule.transition(swap(state), b, a)
            assert next1 == swap(next2)
            assert result1 == {0: 0, 1: 2, 2: 1}[result2]


def test_transition_against_reference():
    """all states and legal joint actions of many random rules, against a second implementation"""
    kinds = set()
    for rule in RANDOM_RULES:
        reference = Reference(rule)
        kinds |= {("symmetric", rule.symmetric), ("cover", rule.cover), ("limit", rule.max_defence),
                  ("levels", rule.level)}
        for s in range(0, rule.n_states, 1 + rule.n_states // 60):
            s1, s2, k1, k2 = rule.decode_state(s)
            state = (s1, k1), (s2, k2)
            legal = [list(reference.legal(state, i)) for i in (0, 1)]
            assert np.flatnonzero(rule.available_actions(s1, s2, k1)).tolist() == list(map(reference.number, legal[0]))
            assert np.flatnonzero(rule.mirror.available_actions(s2, s1, k2)).tolist() \
                == list(map(reference.number, legal[1]))
            for a, b in itertools.product(*legal):
                expected, winner = reference.play(state, (a, b))
                next_state, result = rule.transition((s1, s2, k1, k2), reference.number(a), reference.number(b))
                assert result == {None: 0, 0: 2, 1: 1}[winner]
                if winner is None:
                    (t1, l1), (t2, l2) = expected
                    assert next_state == (t1, t2, l1, l2)
    assert len(kinds) >= 2 + 2 + 5 + 3  # the sample is varied


def test_symmetric_rule_with_plain_settings_is_the_old_rule():
    rule = Rule(5, 3, 1, attack_cost=(1, 2, 3), defence_cost=[0, 0, 0], charge=1, cover=False, player2={})
    assert rule.symmetric and rule.mirror is rule
    assert (rule.cost == Rule(5, 3, 1).cost).all() and (rule.result == Rule(5, 3, 1).result).all()
    assert repr(Rule(5, 3, 1)) == "Rule(n_max_energy=5, level=3, init_energy=1, max_defence=None)"


def test_nothing_is_limited_unless_asked():
    rule = Rule()
    assert rule.n_max_energy is None and rule.max_defence is None and rule.symmetric
    with pytest.raises(ValueError, match="energy caps"):
        YunEnv()


def test_number_of_levels_follows_from_the_costs():
    assert Rule(attack_cost=(1, 3)).level == Rule(level=2, attack_cost=(1, 3)).level == 2
    rule = Rule(level=2, player2=dict(attack_cost=(1, 2, 3, 4)))
    assert [len(p["attack_cost"]) for p in rule.players] == [2, 4]
    rule = Rule(attack_cost=(2, 2), player2=dict(level=3))
    assert [p["attack_cost"] for p in rule.players] == [(2, 2), (1, 2, 3)]
    assert eval(repr(rule)) == rule
    assert Rule(level=2, player2=dict(attack_cost=None)).symmetric


def test_mirror_and_arguments_round_trip():
    for rule in RANDOM_RULES:
        assert Rule(**rule.to_dict()) == rule and rule.mirror.mirror == rule
        assert Rule(**rule.mirror.to_dict()) == rule.mirror
        assert eval(repr(rule)) == rule
        if not rule.symmetric:
            assert rule.mirror != rule


def test_covering_and_missing_actions():
    rule = Rule(9, 3, 9, cover=True)
    assert [rule.transition((9, 9, 0, 0), 5, b)[1] for b in (1, 2, 3)] == [0, 0, 1]  # defence level 2
    assert [rule.transition((9, 9, 0, 0), b, 5)[1] for b in (1, 2, 3)] == [0, 0, 2]
    rule = Rule(9, init_energy=9, attack_cost=(1, None, 3), player2=dict(attack_cost=(2,)))
    assert rule.level == 3
    assert rule.available_actions(9, 9).tolist() == [True, True, False, True, True, False, False]
    assert rule.mirror.available_actions(9, 9).tolist() == [True, True, False, False, True, False, True]


def test_no_cap_and_no_defences():
    rule = Rule(None, 2, 0, max_defence=0)
    assert rule.transition((10 ** 6, 3, 0, 0), 0, 0)[0] == (10 ** 6 + 1, 4, 0, 0)
    assert not rule.available_actions(5, 5)[3:].any()
    assert rule.n_states is None
    with pytest.raises(ValueError):
        rule.encode_state(1, 1)
    assert rule.capped(4) == Rule(4, 2, 0, max_defence=0)
    assert Rule(3, 2, 0).capped(4) == Rule(3, 2, 0)


@pytest.mark.parametrize("settings", [dict(attack_cost=(1, -1)), dict(attack_cost=()), dict(defence_cost=(0, 0, 0, 0)),
                                      dict(charge=-1), dict(max_defence=-1), dict(init_energy=6), dict(level=0),
                                      dict(defence_cost=.5), dict(player2=dict(colour=1)), dict(attack_cost=(1, 2)),
                                      dict(player2=dict(level=2, attack_cost=(1, 2, 3, 4)))], ids=str)
def test_impossible_rules_are_rejected(settings):
    with pytest.raises(ValueError):
        Rule(**{**dict(n_max_energy=5, level=3, init_energy=1), **settings})


def test_illegal_actions_lose_for_either_player():
    rule = Rule(5, 3, 1)
    for bad in (3, 6):  # attack without the energy, defence against an impossible attack
        assert rule.step(1, 1, bad, 0) == (1, 1, 1)
        assert rule.step(1, 1, 0, bad) == (1, 1, 2)
        assert rule.step(1, 1, bad, bad) == (1, 1, 0)


def test_defence_limit():
    rule = Rule(5, 3, 0, max_defence=4)
    state = (1, 1, 0, 0)
    for i in range(4):
        assert rule.available_actions(*state[:3])[4]
        state, result = rule.transition(state, 4, 0 if i == 0 else 4)
        assert result == 0 and state[2] == i + 1
    assert not rule.available_actions(*state[:3])[4:].any()
    assert rule.transition(state, 4, 0)[1] == 1
    assert rule.transition(state, 0, 0)[0][2] == 0  # charging resets the count


@pytest.mark.parametrize("rule", RULES + [r for r in RANDOM_RULES if not r.symmetric][:3], ids=str)
def test_env_follows_rule_and_seed(rule):
    env = YunEnv(rule=rule)
    policy = np.ones((env.observation_space.n, env.action_space.n))

    def play(seed):
        agent = Agent(policy, rng=np.random.default_rng(seed))
        observation, _ = env.reset(seed=seed, opponent=Agent(policy), train=True)
        log = [observation]
        done = False
        while not done and len(log) < 200:
            action = agent.step(observation, Amask=env.available_actions(observation))
            last = observation
            observation, reward, terminated, truncated, info = env.step(action)
            state, result = rule.transition(rule.decode_state(last), action, info["opponent_action"][0])
            assert result == info["game_state"]
            assert observation == (rule.encode_state(*state) if result == 0 else rule.n_states + result - 1)
            assert reward == {0: 0, 1: -1, 2: 1}[result]
            log.append((action, observation))
            done = terminated or truncated
        return log

    logs = [play(seed) for seed in range(20)]
    assert logs == [play(seed) for seed in range(20)]
    env.reset(seed=3)
    env.opponent = None  # random opponent
    assert env.available_actions(env._oppo_obs(), rule.mirror)[env.step(0)[-1]["opponent_action"][0]]


def test_revisits_end_the_episode_only_on_request():
    rule = Rule(2, 2, 1)
    charge = np.eye(rule.n_max_actions)[np.zeros(rule.n_states + 2, int)]
    for flag, steps in ((True, 2), (False, 10)):
        env = YunEnv(rule=rule, max_episode_steps=10, truncate_revisits=flag)
        env.reset(seed=0, opponent=Agent(charge))
        n = 1
        while not env.step(0)[3]:
            n += 1
        assert n == steps
