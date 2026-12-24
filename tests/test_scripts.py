import functools
import os
import subprocess
import sys

import numpy as np
import pytest

from src.model.checkpoint import load_model
from src.model import cli
from src.model.cli import EXAMPLES, SHIPPED, solved_model
from src.model.env import Rule, YunEnv
from src.model.eval import mean_value
from src.model.exact import exploitability, solve
from src.model.train import PSRO_Q, population_regret, solve_nash


def script(root, module, *args, ok=True, text=None):
    run = subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True, cwd=root, input=text,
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


UNEQUAL = ["--max_energy", 4, "--attack_cost", "1,3", "--defence_cost", 1, "--init_energy", 0, "--cover", "yes",
           "--player2", "max_energy=3", "max_defence=2", "defence_cost=0,1", "charge=2"]
UNEQUAL_RULE = Rule(4, init_energy=0, attack_cost=(1, 3), defence_cost=1, cover=True,
                    player2=dict(n_max_energy=3, max_defence=2, defence_cost=(0, 1), charge=2))
UNCAPPED = ["--max_energy", "none", "--levels", 1, "--init_energy", 0]


@pytest.mark.parametrize("options, rule", [(UNEQUAL, UNEQUAL_RULE), (UNCAPPED, Rule(None, 1, 0))], ids=["unequal", "uncapped"])
@pytest.mark.parametrize("module", ["src.model.exact", "src.model.train"])
def test_scripts_accept_any_rule(root, tmp_path, module, options, rule):
    out = script(root, module, *options, "--model_file", tmp_path / "m")
    assert "value for player 1 at the start" in out and "NOT SETTLED" not in out
    loaded, model = load_model(tmp_path / "m")
    assert loaded == rule and ("nash2" in model) != rule.symmetric and ("box" in model) == (rule.n_states is None)
    out = script(root, "src.model.eval", "--model_file", tmp_path / "m", "--seed", 0, "--exact", "--run", "--stats",
                 "--selfplay", "--num_matches", 50, "--max_steps", 50)
    assert "start of the game" in out


def test_main_solves_a_new_rule_once(root, tmp_path):
    options = [*UNEQUAL, "--seat", 2, "--seed", 0, "--cache", tmp_path / "cache"]
    first = script(root, "src.main", *options, text="0\n" * 500)
    second = script(root, "src.main", *options, text="0\n" * 500)
    assert "Solving this rule" in first and "Solving this rule" not in second
    assert first[first.index("Round 1"):] == second[second.index("Round 1"):]
    assert "Game over - [0]: COM win!" in first and len(list((tmp_path / "cache").iterdir())) == 1
    assert solved_model(EXAMPLES["house"], tmp_path / "no") == SHIPPED and not (tmp_path / "no").exists()


def test_default_rule_has_no_cap_and_no_limit(root, tmp_path):
    out = script(root, "src.main", "--cache", tmp_path, text="")
    assert "cap: no limit" in out and "defences in a row: no limit" in out
    script(root, "src.model.exact", "--model_file", tmp_path / "x")
    assert load_model(tmp_path / "x")[0] == EXAMPLES["plain"] == Rule()


def test_unsettled_results_stay_visible(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "solve", functools.partial(solve, max_states=100))
    rule = Rule(None, 3, 1, cover=True, player2=dict(cover=False))
    first = solved_model(rule, tmp_path)
    assert "NOT SETTLED" in capsys.readouterr().out
    assert solved_model(rule, tmp_path) == first
    out = capsys.readouterr().out
    assert "NOT SETTLED" in out and "Solving" not in out


def test_unusable_cache_files_are_replaced(tmp_path, monkeypatch, capsys):
    rule = Rule(2, 2, 0)
    file = solved_model(rule, tmp_path)
    good = file.read_bytes()
    for bad in (b"xx", b"", good[:len(good) // 2], good[:200] + bytes(50) + good[250:]):
        file.write_bytes(bad)
        capsys.readouterr()
        assert solved_model(rule, tmp_path) == file and "Solving" in capsys.readouterr().out
        assert load_model(file)[0] == rule
    monkeypatch.setattr(cli, "VERSION", cli.VERSION + 1)  # a solution by an older solver
    assert solved_model(rule, tmp_path) != file and "Solving" in capsys.readouterr().out
    monkeypatch.undo()
    other = solved_model(Rule(3, 2, 0), tmp_path)
    file.write_bytes(other.read_bytes())
    capsys.readouterr()
    assert solved_model(rule, tmp_path) == file and "Solving" in capsys.readouterr().out


@pytest.mark.parametrize("module, options, message", [
    ("src.main", ["--levels", 2, "--attack_cost", "1,2,3"], "level is 2"),
    ("src.main", ["--player2", "levels=2", "attack_cost=1,2,3,4"], "level is 2"),
    ("src.main", ["--max_defence", 5000], "max_states"),
    ("src.model.eval", ["--max_defence", 5000], "max_states"),
    ("src.model.exact", ["--max_defence", 5000], "max_states"),
    ("src.model.train", ["--max_defence", 5000], "max_states"),
    ("src.main", ["--bot", "x.npz", "--levels", 2], "either --bot or"),
    ("src.main", ["--attack_cost", "1,x"], "--attack_cost"),
    ("src.main", ["--player2", "colour=2"], "--player2"),
    ("src.model.train", ["--algo", "psro", *UNEQUAL], "psro"),
    ("src.model.train", ["--algo", "psro", *UNCAPPED], "psro")])
def test_unusable_options_are_refused(root, module, options, message):
    out = script(root, module, *options, ok=False)
    assert message in out and "Traceback" not in out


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
    options = ["--max_energy", 8, "--levels", 2, "--max_defence", 2, "--model_file", tmp_path / "y"]
    assert "too many to solve at once" in script(root, "src.model.exact", *options, "--max_states", 700)
    assert "too many" not in script(root, "src.model.exact", *options, "--max_states", 729)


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
