"""
Model files: a policy together with the rule it was made for
"""
import json
import numpy as np
from src.model.env import Rule
from src.model.limit import play_outside

OLD_RULE_KEYS = ["n_max_energy", "level", "init_energy", "max_defence"]


def save_model(filename, rule, nash, **data):
    """
    nash is the policy of player 1 (of both players if the rule is symmetric); data can hold
    any other arrays, such as nash2, the policy of player 2
    """
    data = {k: v for k, v in data.items() if v is not None}
    with open(filename, "wb") as f:  # a file object, so that numpy keeps the name as it is
        np.savez_compressed(f, nash=nash, rule=json.dumps(rule.to_dict(), default=int), **data)


def save_solution(filename, rule, solution, **data):
    """rule is the rule to be played, which may have no energy cap, unlike solution.rule"""
    save_model(filename, rule, solution.policy, nash2=None if rule.symmetric else solution.policy2,
               box=[n - 1 for n in solution.rule.shape[:2]] if solution.boxed else None, value=solution.value,
               lower=solution.lower, upper=solution.upper, secured=solution.secured, conceded=solution.conceded, **data)


def load_model(filename, allow_pickle=False):
    """
    return: rule, dict of arrays (at least "nash")
    Reads files of save_model and the older formats: files that store the four oldest settings
    of the rule one by one, a bare policy array such as bot.ckpt and the pickled dictionary
    formerly written by train.py (only with allow_pickle, and only for files you trust). The
    last two do not say which rule they belong to; it is recovered from the shape of the policy
    (start energy 1, no limit on defences, as in the code that made them).
    """
    data = np.load(filename, allow_pickle=allow_pickle)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            data = dict(data)
        if "rule" in data:
            return Rule(**json.loads(str(data.pop("rule")))), data
        rule = [int(data.pop(k)) for k in OLD_RULE_KEYS]
        return Rule(*rule[:3], max_defence=None if rule[3] < 0 else rule[3]), data

    data = data.item() if data.dtype == object else {"nash": data}
    nS, nA = data["nash"].shape
    n_max_energy, level = round((nS - 2) ** 0.5) - 1, (nA - 1) // 2
    rule = Rule(n_max_energy, level, init_energy=1, max_defence=None)
    if (nS, nA) != (rule.n_states + 2, rule.n_max_actions):
        raise ValueError(f"{filename}: {nS}x{nA} is not a policy of this game")
    return rule, data


class Strategy(object):
    """what a model file says about one seat (0 or 1) at any state of its rule, seen from that seat"""

    def __init__(self, rule, model, seat=0):
        self.rule = rule if seat == 0 else rule.mirror
        self.policy = model["nash"] if seat == 0 or rule.symmetric else model["nash2"]
        self.box = self.rule
        if "box" in model:
            cap, cap2 = map(int, model["box"][::1 if seat == 0 else -1])
            self.box = self.rule.capped(cap, cap2)

    def __call__(self, state):
        n1, n2, *_ = self.box.shape
        if state[0] >= n1 or state[1] >= n2:
            return play_outside(self.rule, self.policy, self.box, state)
        return self.policy[self.box.encode_state(*state)]
