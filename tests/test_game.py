import builtins
import subprocess
import sys

import numpy as np
import pytest

from src.game.action import ActionType, BaseAction
from src.game.game import Game
from src.game.player import Player
from src.model.checkpoint import save_solution
from src.model.env import Rule
from src.model.exact import best_response, solve
from rules import random_rule


def make_game(root, bot="exact_def4.npz", bot_first=False, seed=0):
    """bot is the name of a shipped model or a complete path"""
    players = [Player("HUMAN"), Player("COM", is_bot=True)]
    return Game(players[::-1] if bot_first else players, root / "src/model/ckpts" / bot, np.random.default_rng(seed))


def solved_game(root, tmp_path, rule, **options):
    file = tmp_path / "bot.npz"
    save_solution(file, rule, solve(rule, strict=False, **({"max_states": 300} if rule.n_states is None else {})))
    return make_game(root, file, **options)


# no energy cap, for both or for one player; levels, costs, limits and starts that differ
OTHER_RULES = [Rule(None, 3, 1), Rule(None, 1, 0, 2, charge=2),
               Rule(4, init_energy=0, max_defence=1, attack_cost=(1, 3), defence_cost=(0, 1), cover=True,
                    player2=dict(n_max_energy=5, init_energy=1, max_defence=None, attack_cost=(1, 2, 2), charge=2)),
               Rule(3, 2, 1, player2=dict(n_max_energy=None, max_defence=0))]


def to_action(game, player, action_id):
    yun, atk, defs = game.rule.decode_action(action_id)
    if yun:
        return game._make_action(player, ActionType.YUN, 1)
    return game._make_action(player, ActionType.ATTACK if atk else ActionType.DEFENCE, atk or defs)


def human_input(game, player, choose):
    """answers the prompts of the game with the action chosen by choose(state)"""
    queue = []

    def answer(prompt):
        if not queue:
            yun, atk, defs = game.rule.decode_action(choose(game.get_state(player)))
            queue.extend(["2", str(atk)] if atk else ["1", str(defs)] if defs else ["0"])
        reply = queue.pop(0)
        if "level" not in prompt and len(game.get_available_action_level(player, ActionType(int(reply)))) == 1:
            queue.clear()  # a single level is not asked for
        return reply

    return answer


def check_against_rule(game, states):
    """Game against Rule over these states and all legal joint actions; returns the number of cases"""
    rule, (p1, p2) = game.rule, game.player_list
    n = unequal = 0
    for state in states:
        for a in np.flatnonzero(rule.available_actions(state[0], state[1], state[2])):
            for b in np.flatnonzero(rule.mirror.available_actions(state[1], state[0], state[3])):
                game.init_game()
                p1.num_yun, p2.num_yun, p1.num_defense, p2.num_defense = state
                p1.add_action(to_action(game, p1, a))
                p2.add_action(to_action(game, p2, b))
                game._process_round()
                next_state, result = rule.transition(state, a, b)
                assert game.get_state(p1) == next_state
                assert (p1.dead, p2.dead) == (result == 1, result == 2)
                assert game.game_stopped == (result > 0)
                if 1 <= a <= rule.level and 1 <= b <= rule.level and a != b:
                    unequal += 1
                    assert (p1.dead, p2.dead) == (a < b, a > b)  # by level, not by seat
                n += 1
    return n, unequal


@pytest.mark.parametrize("bot", ["exact_def4.npz", "bot.ckpt"])
def test_game_agrees_with_rule(root, bot, capsys):
    game = make_game(root, bot)
    cases = check_against_rule(game, map(game.rule.decode_state, range(game.rule.n_states)))
    if bot == "bot.ckpt":
        assert cases == (996, 94)


@pytest.mark.parametrize("rule", OTHER_RULES + [random_rule(seed) for seed in range(6)], ids=str)
def test_games_by_other_rules(root, rule, tmp_path, monkeypatch, capsys):
    """from both seats: the round, the menu, the bot, and complete games against random play"""
    rng = np.random.default_rng(3)
    for bot_first in (False, True):
        game = solved_game(root, tmp_path, rule, bot_first=bot_first)
        assert game.rule == rule
        small = rule.capped(6, 6)
        states = [small.decode_state(s) for s in rng.integers(0, small.n_states, 25)]
        check_against_rule(game, states)
        check_menus(game, states)
        human = game.player_list[bot_first]
        monkeypatch.setattr(builtins, "input", human_input(game, human, lambda state: rng.choice(
            np.flatnonzero(game.get_rule(human).available_actions(*state[:3])))))
        for _ in range(5):
            game.init_game()
            assert game.get_state(game.player_list[0]) == rule.start
            for _ in range(200):  # some rules allow endless play
                if not game.game_stopped:
                    game.run_once()
            assert sum(p.dead for p in game.player_list) == game.game_stopped


def check_menus(game, states):
    for state in states:
        p1, p2 = game.player_list
        p1.num_yun, p2.num_yun, p1.num_defense, p2.num_defense = state
        for p in (p1, p2):
            menu = {game._encode_action(kind, level) for kind in game.get_available_action_list(p)
                    for level in game.get_available_action_level(p, kind)}
            s1, s2, k1, _ = game.get_state(p)
            assert menu == set(np.flatnonzero(game.get_rule(p).available_actions(s1, s2, k1)))


def test_menu_shows_exactly_the_legal_actions(root):
    game = make_game(root)
    check_menus(game, map(game.rule.decode_state, range(game.rule.n_states)))


def test_costs_and_limits_are_shown(root, tmp_path, monkeypatch, capsys):
    """the rule at the start of the game and the costs in the menu, for each player his own"""
    game = solved_game(root, tmp_path, OTHER_RULES[2], bot_first=True)
    human = game.player_list[1]
    monkeypatch.setattr(builtins, "input", lambda prompt: "0")
    game.player_list[0].num_yun, human.num_yun = 3, 2
    game.run_once()
    out = capsys.readouterr().out
    assert "energy 3/4\tdefences in a row 0/1" in out and "energy 2/5" in out
    assert "+2 energy" in out and "level 1: 1, level 2: 2, level 3: 2" in out and "level 1: free" in out
    game.game_stopped = True
    game.run()
    out = capsys.readouterr().out
    assert "[0]COM" in out and "[1]HUMAN" in out and "1 / 3" in out and "1 / 2 / 2" in out


def test_as_many_defences_in_a_row_as_the_rule_allows(root, capsys):
    game = make_game(root)
    p1, p2 = game.player_list
    p1.num_yun = p2.num_yun = 1
    for i in range(game.rule.max_defence):
        assert ActionType.DEFENCE in game.get_available_action_list(p1)
        p1.add_action(to_action(game, p1, 4))
        p2.add_action(to_action(game, p2, 0))
        game._process_round()
    assert ActionType.DEFENCE not in game.get_available_action_list(p1)


@pytest.mark.parametrize("bot_first", [False, True])
@pytest.mark.parametrize("bot", ["exact_def4.npz", "bot.ckpt"])
def test_random_human_plays_full_games(root, bot, bot_first, monkeypatch, capsys):
    game = make_game(root, bot, bot_first)
    human = game.player_list[bot_first]
    rng = np.random.default_rng(5)

    def choose(state):
        return rng.choice(np.flatnonzero(game.rule.available_actions(*state[:3])))

    monkeypatch.setattr(builtins, "input", human_input(game, human, choose))
    for _ in range(100):
        game.init_game()
        game.run()
        assert sum(p.dead for p in game.player_list) == 1
        out = capsys.readouterr().out
        assert "energy" in out and out.count("Game over") == 1


def test_best_response_wins_as_computed(root, old_bot, monkeypatch, capsys):
    """The exact regret of the old bot, measured by playing through the real game"""
    table, policy = old_bot
    value, response = best_response(table, policy)
    game = make_game(root, "bot.ckpt")
    human = game.player_list[0]
    monkeypatch.setattr(builtins, "input",
                        human_input(game, human, lambda state: response[table.rule.encode_state(*state)].argmax()))
    results = []
    for _ in range(3000):
        game.init_game()
        game.run()
        results.append(-1 if human.dead else 1)
    capsys.readouterr()
    assert abs(np.mean(results) - 0.4828) < 4 * np.std(results) / len(results) ** 0.5


def test_bot_move_is_not_shown_before_the_human_chooses(root, monkeypatch, capsys):
    game = make_game(root, bot_first=True)
    seen = []

    def answer(prompt):
        seen.append(capsys.readouterr().out)
        return "0"

    monkeypatch.setattr(builtins, "input", answer)
    game.run_once()
    assert "energy 0/8" in seen[0] and "COM: " not in seen[0]


def test_bot_never_plays_an_illegal_action(root):
    """even if its model file gives weight to illegal actions"""
    game = make_game(root)
    rule, com = game.rule, game.player_list[1]
    game.strategies[1].policy = np.ones_like(game.strategies[1].policy)
    for state in map(rule.decode_state, range(0, rule.n_states, 7)):
        com.num_yun, game.player_list[0].num_yun, com.num_defense, game.player_list[0].num_defense = state
        legal = rule.available_actions(*state[:3])
        for _ in range(10):
            action = game._handle_com_player_action(com)
            assert legal[game._encode_action(action.action_type, action.level)]


def test_two_players_only(root):
    with pytest.raises(ValueError):
        Game([Player("A"), Player("B"), Player("C")], root / "src/model/ckpts/bot.ckpt")


def test_str_and_repr(root):
    action = BaseAction(ActionType.ATTACK, 0, [1], 2)
    assert str(action) == "ATTACK! (lvl 2)"
    assert "ATTACK" in repr(action)
    player = Player("A")
    player.add_action(action)
    assert repr(action) in repr(player)
    with pytest.raises(Exception, match="7 player can't be found"):
        make_game(root).get_player_by_id(7)


@pytest.mark.parametrize("cwd", [".", "src", "/"])
@pytest.mark.parametrize("extra", [[], ["--rule", "house"], ["--bot", "src/model/ckpts/bot.ckpt"]])
def test_main_script(root, cwd, extra, tmp_path):
    """complete games of the real program; a human who only charges is attacked sooner or later"""
    extra = ["--bot", str(root / extra[1])] if extra[:1] == ["--bot"] else [*extra, "--cache", str(tmp_path)]
    text = "x\n9\n" + "0\n" * 500  # two invalid answers first
    for seed in range(2):
        run = subprocess.run([sys.executable, str(root / "src/main.py"), "--seed", str(seed), *extra], input=text,
                             capture_output=True, text=True, cwd=root / cwd, timeout=60)
        assert run.returncode == 0, run.stderr
        assert run.stdout.count("Invalid action") == 2
        assert "Game over - [1]: COM win!" in run.stdout


def test_main_script_ends_quietly_without_input(root, tmp_path):
    run = subprocess.run([sys.executable, "src/main.py", "--cache", str(tmp_path)], input="", capture_output=True, text=True, cwd=root)
    assert run.returncode == 0 and "Game stopped" in run.stdout and not run.stderr
