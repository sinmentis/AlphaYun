"""
Rules on the command line, and the model files that go with them
"""
import argparse, hashlib, json, os, time
from pathlib import Path
from src.model.checkpoint import load_model, save_solution
from src.model.env import Rule
from src.model.exact import VERSION, Solution, solve
from src.model.limit import LAWS, law_name

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "src" / "model" / "ckpts" / "exact_def4.npz"
CACHE = ROOT / ".cache"

# Named examples to start from. No number in them is special; every setting can be changed.
EXAMPLES = {
    "plain": Rule(),  # no energy cap and no limit on defences
    "house": Rule(8, 3, 0, max_defence=4),  # the rule of the shipped bot exact_def4.npz
    "report": Rule(5, 3, 1),  # the rule of the original report
}


def _limit(text):
    return None if text.lower() in ("none", "no") else int(text)


def _costs(text):
    """1,2,4 -> (1, 2, 4); none for an action that the player does not have"""
    return tuple(_limit(x) for x in text.split(","))


def _defence_cost(text):
    return _costs(text) if "," in text else int(text)


def _yes(text):
    if text.lower() not in ("yes", "no"):
        raise ValueError
    return text.lower() == "yes"


SETTINGS = {
    "n_max_energy": (["--max_energy", "--Smax"], _limit, "most energy a player can hold, or none"),
    "level": (["--levels", "--Amax"], int, "number of attack levels; level k costs k unless --attack_cost is given"),
    "init_energy": (["--init_energy"], int, "energy at the start"),
    "max_defence": (["--max_defence"], _limit, "defences allowed in a row, 0 for no defences, or none for no limit"),
    "attack_cost": (["--attack_cost"], _costs, "cost of every attack level, for example 1,2,4"),
    "defence_cost": (["--defence_cost"], _defence_cost, "cost of a defence, one number or one per level"),
    "charge": (["--charge"], int, "energy gained by charging"),
    "cover": (["--cover"], _yes, "yes if a defence also stops the attacks below its level, or no"),
}
SHORT = {name[2:]: key for key, (names, _, _) in SETTINGS.items() for name in names}


def _player2(text):
    """max_defence=2 -> ("max_defence", 2)"""
    name, value = text.split("=")
    if name not in SHORT:
        raise ValueError
    return SHORT[name], SETTINGS[SHORT[name]][1](value)


def add_rule_arguments(parser):
    group = parser.add_argument_group("rule of the game", "start from a named example and change what you like: "
                                      + "; ".join(f"{k} is {v}" for k, v in EXAMPLES.items()))
    group.add_argument("--rule", choices=list(EXAMPLES), help="named example (default: plain)", default=None)
    for key, (names, kind, text) in SETTINGS.items():
        group.add_argument(*names, dest=key, type=kind, help=text, default=argparse.SUPPRESS)
    group.add_argument("--player2", nargs="+", type=_player2, metavar="SETTING=VALUE", default=[],
                       help="settings of player 2 if they differ, for example: --player2 max_defence=2 attack_cost=1,3")


def rule_given(args):
    """whether the command line says anything about the rule"""
    return bool(args.rule or args.player2 or any(hasattr(args, k) for k in SETTINGS))


def rule_from_args(parser, args):
    settings = EXAMPLES[args.rule or "plain"].to_dict()
    given = {k: getattr(args, k) for k in SETTINGS if hasattr(args, k)}
    if "level" in given:
        settings.pop("attack_cost")
    try:
        return Rule(**{**settings, **given, "player2": dict(args.player2) or None})
    except ValueError as e:
        parser.error(str(e))


def report(rule, solution, tol=1e-6):
    """print what is known about the start of the game"""
    s = solution.rule.encode_state(*rule.start)
    low, high = solution.lower[s], solution.upper[s]
    if solution.boxed:
        n1, n2, *_ = solution.rule.shape
        print(f"solved with energies up to {n1 - 1} and {n2 - 1}; leaving this box counts as the worst case")
        if rule.n_states is not None:
            print(f"(all {rule.n_states} states are too many to solve at once, unless --max_states of src.model.exact "
                  "allows it)")
    if high - low < tol:
        print(f"value for player 1 at the start: {(low + high) / 2 + 0.0:.6f}, uncertainty {high - low:.0e} "
              "(win 1, loss -1, endless play 0)")
    else:
        print(f"NOT SETTLED: the value for player 1 at the start is between {low:.6f} and {high:.6f}")
    print(f"exploitability: start {solution.exploitability[s]:.2e}"
          + ("" if solution.boxed else f", max {solution.exploitability.max():.2e}"))
    print(f"for large energies: {law_name(rule)}, {LAWS[law_name(rule)]}")


def _read_cached(file, rule):
    """the solution in a file of the cache, None if it cannot be used"""
    try:
        stored, model = load_model(file)
        if stored != rule or model["solver"] != VERSION:
            return None
        boxed = "box" in model
        table_rule = rule.capped(*map(int, model["box"])) if boxed else rule
        solution = Solution(table_rule, model["value"], model["lower"], model["upper"], model["nash"],
                            model["nash" if rule.symmetric else "nash2"], model["secured"], model["conceded"], 0, boxed)
        shape = table_rule.n_states + 2, rule.n_max_actions
        return solution if solution.policy.shape == solution.policy2.shape == shape else None
    except Exception:  # a damaged file can fail in many ways, and all it costs is to solve again
        return None


def solved_model(rule, cache=CACHE):
    """
    file with a solution of this rule: the shipped one, one that was solved before, or a new one.
    What is known about the value is printed every time, so that an unsettled result stays visible.
    """
    if load_model(SHIPPED)[0] == rule:
        return SHIPPED
    name = hashlib.sha256(json.dumps(rule.to_dict(), default=int, sort_keys=True).encode()).hexdigest()[:16]
    file = Path(cache) / f"rule_{name}_v{VERSION}.npz"
    solution = _read_cached(file, rule) if file.exists() else None
    if solution is not None:
        print(f"using the solution in {file}")
        report(rule, solution)
        return file
    print("Solving this rule, which is needed only once...", flush=True)
    start = time.time()
    solution = solve(rule, strict=False)
    print(f"solved in {round(time.time() - start, 1)}s")
    report(rule, solution)
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.part")
    save_solution(part, rule, solution, solver=VERSION)
    part.replace(file)  # so that an interrupted run leaves no broken file
    return file
