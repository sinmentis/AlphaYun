import os
import subprocess
import sys

import numpy as np
import pytest

from src.model.checkpoint import load_model
from src.model.env import Rule, YunEnv
from src.model.eval import mean_value
from src.model.exact import exploitability
from src.model.train import PSRO_Q, population_regret, solve_nash


def script(root, module, *args, ok=True):
    run = subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True, cwd=root,
                         env={**os.environ, "MPLBACKEND": "Agg"}, timeout=300)
    assert (run.returncode == 0) == ok, run.stderr
    return run.stdout + run.stderr


def test_train_and_eval_psro(root, tmp_path):
    small = ["--algo", "psro", "--Smax", 2, "--Amax", 2, "--num_iters", 3, "--num_steps_per_iter", 300]
    data = []
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        file = tmp_path / name
        out = script(root, "src.model.train", *small, "--step_size", 0.05, "--gamma", 0.8, "--seed", seed,
                     "--model_file", file)
        assert f"running with seed {seed}" in out and "step_size=0.05" in out
        rule, model = load_model(file)
        assert (rule.n_max_energy, rule.level) == (2, 2)
        assert len(model["pi"]) == len(model["R"]) == len(model["expl"]) == len(model["pop_regret"]) == 3
        assert model["expl"][-1] == pytest.approx(exploitability(rule, model["nash"])[rule.encode_state(1, 1)])
        data.append(model)
    assert (data[0]["pi"] == data[1]["pi"]).all() and (data[0]["R"] == data[1]["R"]).all()
    assert not (data[0]["pi"][0] == data[2]["pi"][0]).all()
    # the rule comes from the file, no need to repeat it
    out = script(root, "src.model.eval", "--model_file", tmp_path / "a", "--seed", 0, "--run", "--stats", "--tour",
                 "--exact", "--max_steps", 20)
    assert "running with seed 0" in out and "Example match" in out


def test_train_double_oracle_script(root, tmp_path):
    script(root, "src.model.train", "--Smax", 3, "--Amax", 2, "--max_defence", 1, "--seed", 0,
           "--model_file", tmp_path / "do")
    rule, model = load_model(tmp_path / "do")
    assert rule.max_defence == 1 and exploitability(rule, model["nash"]).max() < 1e-8


@pytest.mark.parametrize("bot, start", [("bot.ckpt", "0.482791"), ("exact_def4.npz", "0.000000")])
def test_eval_reads_shipped_models(root, bot, start):
    out = script(root, "src.model.eval", "--model_file", f"src/model/ckpts/{bot}", "--seed", 0, "--exact", "--run",
                 "--stats", "-s", 3, "--selfplay", "--num_matches", 200)
    assert f"start of the game: {start}" in out
    script(root, "src.model.eval", "--model_file", f"src/model/ckpts/{bot}", "--tour", ok=False)


def test_mean_value_over_visits():
    """averages over the visits, not over states or defence counters; terminal states are left out"""
    rule = Rule(1, 1, 0, max_defence=1)
    returns, visits = np.zeros((2, rule.n_states + 2))
    a, b = rule.encode_state(1, 0, 0, 0), rule.encode_state(1, 0, 1, 1)
    returns[[a, b]], visits[[a, b]] = [3, -1], [3, 5]
    returns[-1] = visits[-1] = 100
    assert mean_value(returns, visits, rule).tolist() == [[0, 0], [0.25, 0]]


def test_exact_script(root, tmp_path):
    out = script(root, "src.model.exact", "--Smax", 3, "--Amax", 2, "--max_defence", 2, "--model_file", tmp_path / "x")
    assert "exploitability" in out and load_model(tmp_path / "x")[0].max_defence == 2


def test_meta_game_lp():
    rps = np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]])
    assert solve_nash(rps) == pytest.approx([1 / 3] * 3)
    with pytest.raises(RuntimeError):
        solve_nash(np.ones((2, 2)))


def test_population_regret_is_not_exploitability():
    """The old metric sees nothing wrong with a single pure strategy that always loses"""
    env = YunEnv(rule=Rule(5, 3, 1), max_episode_steps=20, truncate_revisits=True)
    env.reset(seed=0)
    pi = np.eye(7)[np.zeros((1, 38), int)]  # always charge
    assert population_regret(env, pi[0], pi, Ne=20) == 0
    assert exploitability(env.rule, pi[0])[env.rule.encode_state(1, 1)] == pytest.approx(1)
