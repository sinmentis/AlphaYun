import itertools

import numpy as np
import pytest

from src.model.agent import Agent
from src.model.env import Rule, YunEnv

RULES = [Rule(5, 3, 1), Rule(3, 2, 0, max_defence=2), Rule(4, 3, 0, max_defence=4)]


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


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_env_follows_rule_and_seed(rule):
    env = YunEnv(rule=rule)
    policy = np.ones((env.observation_space.n, env.action_space.n))

    def play(seed):
        agent = Agent(policy, rng=np.random.default_rng(seed))
        observation, _ = env.reset(seed=seed, opponent=Agent(policy), train=True)
        log = [observation]
        done = False
        while not done:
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
    assert env.available_actions(env._oppo_obs())[env.step(0)[-1]["opponent_action"][0]]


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
