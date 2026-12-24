# AlphaYun

Guess what's the best strategy for Bor-Bor Zan

“运”是一种起源于民间的口头游戏。方便简洁，只需要一双手，随时随地都能进行。非常锻炼玩家的反应力、记忆力和创造力，是休闲娱乐、放松心情的好方法。

## Quick Start
Tested with Python 3.12. At least 3.10 is needed; other versions are untested. From the root of the repository:
```
pip install -r requirements.txt
python src/main.py
```
You play against a solved strategy. Without options there is no energy cap and no limit on defences. Every number of the rule can be changed on the command line; a new rule is solved first, and the solution is kept in `.cache`. That mostly takes seconds, and minutes for rules with ten thousand states or more:
```
python src/main.py --max_defence 2 --max_energy 10
python src/main.py --attack_cost 1,3,4 --defence_cost 1 --player2 max_defence=1 --seat 2
python src/main.py --bot src/model/ckpts/bot.ckpt     # the bot of the original report, with its own rule
```

## Rules
Both players choose at the same time, every round: charge, attack at some level, or defend at some level.

- An attack wins unless it is stopped. The higher of two attacks wins, equal attacks cancel.
- A defence stops only an attack of the same level (or also lower ones, see `cover`).
- You can only defend against a level that your opponent has the energy for.

Everything else is a parameter. None of the values has a special role in the game, the solver or the theory.

| setting of `Rule` | option | meaning | values | default, `Rule()` |
| --- | --- | --- | --- | --- |
| `level` | `--levels` | number of attack levels | 1, 2, ... | 3 |
| `attack_cost` | `--attack_cost` | cost of every attack level | whole numbers from 0 | 1, 2, ..., `level` |
| `defence_cost` | `--defence_cost` | cost of a defence, one number or one per level | whole numbers from 0 | 0 |
| `charge` | `--charge` | energy gained by charging | 0, 1, ... | 1 |
| `init_energy` | `--init_energy` | energy at the start | 0, 1, ... | 1 |
| `n_max_energy` | `--max_energy` | most energy a player can hold | 0, 1, ... or none | none |
| `max_defence` | `--max_defence` | defences allowed in a row | 0, 1, ... or none | none |
| `cover` | `--cover` | a defence also stops lower attacks | yes or no | no |
| `player2` | `--player2` | any of these settings that differ for player 2 | `name=value ...` | same as player 1 |

Two particular rules have names, only as examples to start from: `--rule report` is the rule of the original report (cap 5), and `--rule house` is the rule of the shipped bot (cap 8, 4 defences in a row, start 0). `--rule report --max_energy 12` changes one setting. The rule is defined in one place, `Rule` in [src/model/env.py](./src/model/env.py); the game, the training environment and the solver use the same transition function. A model file stores the rule it was made for.

## Solving, training and evaluating
```
python -m src.model.exact --rule house --model_file my_bot.npz
python -m src.model.eval --model_file my_bot.npz --exact --stats
python src/main.py --bot my_bot.npz
python -m pytest tests
```
All scripts take the options in the table above. `--stats` opens plot windows, and the program goes on when you close them. A win is worth 1, a loss -1 and endless play 0.

**What is guaranteed.** The solver returns a policy for each player and computes an exact best response to both. What a policy secures against its best response is a bound of the value of the game, from below for player 1 and from above for player 2. Where the bounds meet, the value is known. If they do not meet within `--tol`, `solve` raises `Unsettled`, and the scripts print the two bounds. "Exact" means solved from the full rule table in floating point, not estimated from sampled games. The bounds are not computed with interval arithmetic, so they are numerical results and not proofs.

- *Any finite rule.* The whole game is solved if the table fits: by default up to 5 million combinations of a state and two actions, about 100,000 states with three levels. In our tests such a table took one to one and a half gigabytes of memory, and about one minute with a limit on defences or ten minutes with a cap of 315 and no limit. `--max_states` of `src.model.exact` changes this number. A larger game is solved like one without a cap, see below, and the output says so. On 3,500 random rules, with equal and unequal players, the bounds met within 4e-7 in every state. These are `random_rule(seed)` in [tests/rules.py](./tests/rules.py) for the seeds 0 to 3499.
- *Near-certain wins.* In some rules a player can win with probability above 1-e for every e, but no single policy reaches 1. The solver finds these states by a separate argument, so the value is right, but the policy it returns there can be much weaker than the value. In about 2% of these random rules it loses more than 0.01 from some state. `exploitability` reports this.
- *No energy cap, or too many states.* The game is solved on a growing box of energies, in which leaving the box counts as the worst case for the player whose policy is computed. Both bounds therefore hold in the real game, whatever is played outside the box. The box grows until they meet at the start of the game, or at the states you ask for; at other states they can be further apart. Outside it the bot plays the strategy behind the limit law if there is one, else as at the nearest state of the box. This choice has no guarantee of its own, and where values approach the law slowly it can be poor.
- *With a discount.* `--gamma` below 1 makes a win after k more rounds worth gamma^k. The bounds hold for this game too, with and without a cap.
- *Not settled.* Without a cap, a few rules keep a wide gap in every box we could solve. An example is `Rule(None, 3, 1, cover=True, player2=dict(cover=False))`, where only player 1 can stop everything for free. The value there is only known to lie between about 0.49 and 1. `--max_states` allows larger boxes.

| bot | rule | exploitability from the start |
| --- | --- | --- |
| `exact_def4.npz` | `house` | below 1e-9, also from every other state |
| `bot.ckpt` (original report) | `report` | 0.483 |

`python -m src.model.train` learns a strategy with a state-level double oracle and exact best responses, and stops when the exact exploitability is below 1e-8 in the solved box. Without a cap the printed bound for the real game can be a little larger (2e-8 for the default rule). `--algo psro` runs the original method and is kept as a historical baseline, only for equal players and a finite cap.

## Large energies
`limit_law(rule, n, m)` in [src/model/limit.py](./src/model/limit.py) gives the win probability that player 1 tends to when he holds n, his opponent m, and both are large. Four things matter for each player: the cost of the top attack, the cost of the defence against it, the limit on defences, and whether he has a weaker attack that the other's defence against the top attack does not stop. If both have such an attack, defences are free, attack costs are equal and there are no limits, the law is the energy share n/(n+m). If defending costs at least as much as attacking, whoever can pay for more top attacks wins. The function returns None for rules without a known law. How certain each case is, proved or not, is written in one table, `LAWS`, in the same file, and `eval.py --exact` prints it next to the solved value. With a limit on defences and a missing weaker attack, the law is proved only for rules in which the opponent's energy does not decide which defences are allowed ([research/COUNTER_LIMITS.md](./research/COUNTER_LIMITS.md), Section 8.5); for the rules here it rests on solved examples.

The law says nothing exact about small energies, and the approach to it can be slow. In the example at the top of `limit.py` the law gives a win probability of 1, but the solved win probability is still 0.47 when the players hold 42 and 28. No human has checked the proofs in `research/`.

## The original report
The original [report](./best_strategy.ipynb) and its figures are kept as they were. **Its claim to have found an approximate equilibrium with a small epsilon is withdrawn.** The number it called exploitability only compared the strategy with its own training population; an exact best response wins 0.483 per game on average against the published bot (win 1, loss -1). To check this:
```
python -m src.model.eval --model_file src/model/ckpts/bot.ckpt --exact
```
A full [review](./research/REVIEW.md) of the original work and an index of the [follow-up research](./research/README.md) are in `research/`. `tests/test_game.py` confirms the number by playing the best response against the bot through the real game.

The graph below is from that report. It shows the probability of the actions "C"(charge), "A"(attack), and "D"(defend) of the original bot at each game state (s1,s2). For example, at (s1,s2)=(2,3) player 1 has 2 energy and player 2 has 3. It is not the optimal strategy; `eval.py --stats` draws the same graph for any model file.

<img src = "imgs/Q6x6.png" width ="70%" />

## Changes from the original code
In the game:
- The higher attack wins in both seats. Before, the first player won when both attacked at different levels.
- The energy cap is a parameter, and the bot plays by the same cap as the game. Before, there was no cap in play, while the bot was trained with a cap of 5.
- The number of levels, all costs, the charge, the start, the limit on defences and differences between the players are parameters too.
- A defence against an attack that the opponent cannot afford is no longer offered.
- There are exactly two players, and a bot is made with `Player(name, is_bot=True)`; the name "COM" alone has no effect any more.
- The move of the computer is shown only after you have chosen.

In training and evaluation:
- `train.py` uses the double oracle and the same default rule as the other scripts, without a cap (before: PSRO, energy cap 2 and 2 levels). `--algo psro` needs a cap, for example `--rule report`. The default model file of `train.py` and `eval.py` is `Qh.npz` (before: `Qh.npy`); older files can still be read.
- `eval.py` takes the rule from the model file. Without `--model_file` it solves the rule given by the options. With neither, it uses `Qh.npz`, the default output of `train.py`, if that file exists, and otherwise solves the default rule. `--Smax` and `--Amax` are still accepted as names of `--max_energy` and `--levels`.
- `YunEnv` stops after 1000 steps by default (before: 20) and no longer ends an episode when a state comes back. `--algo psro` still uses both original settings.
- PSRO no longer trains a last strategy that is never evaluated, and its old metric is now called `pop_regret`.
- An illegal action loses for whichever player makes it; if both act illegally, the round is void. Before, the opponent's illegal actions were not checked, and the agent lost if both were illegal.
- All random numbers come from one seeded generator, so a seed gives other results than in the old code.
