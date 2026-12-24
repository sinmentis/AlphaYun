"""
Model files: a policy together with the rule it was made for
"""
import numpy as np
from src.model.env import Rule

RULE_KEYS = ["n_max_energy", "level", "init_energy", "max_defence"]


def save_model(filename, rule, nash, **data):
    """nash is the policy to be played; data can hold any other arrays"""
    rule_data = {k: -1 if getattr(rule, k) is None else getattr(rule, k) for k in RULE_KEYS}
    with open(filename, "wb") as f:  # a file object, so that numpy keeps the name as it is
        np.savez_compressed(f, nash=nash, **rule_data, **data)


def load_model(filename, allow_pickle=False):
    """
    return: rule, dict of arrays (at least "nash")
    Reads files of save_model and the two older formats: a bare policy array such as bot.ckpt
    and the pickled dictionary formerly written by train.py (only with allow_pickle, and only
    for files you trust). Those do not say which rule they belong to; it is recovered from the
    shape of the policy (start energy 1, no limit on defences, as in the code that made them).
    """
    data = np.load(filename, allow_pickle=allow_pickle)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            data = dict(data)
        rule = [int(data.pop(k)) for k in RULE_KEYS]
        return Rule(*rule[:3], max_defence=None if rule[3] < 0 else rule[3]), data

    data = data.item() if data.dtype == object else {"nash": data}
    nS, nA = data["nash"].shape
    n_max_energy, level = round((nS - 2) ** 0.5) - 1, (nA - 1) // 2
    rule = Rule(n_max_energy, level)
    if (nS, nA) != (rule.n_states + 2, rule.n_max_actions):
        raise ValueError(f"{filename}: {nS}x{nA} is not a policy of this game")
    return rule, data
