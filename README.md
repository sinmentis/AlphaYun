# AlphaYun

Guess what's the best strategy for Bor-Bor Zan

“运”是一种起源于民间的口头游戏。方便简洁，只需要一双手，随时随地都能进行。非常锻炼玩家的反应力、记忆力和创造力，是休闲娱乐、放松心情的好方法。

## Quick Start
Tested with Python 3.12. At least 3.10 is needed; other versions are untested. From the root of the repository:
```
pip install -r requirements.txt
python src/main.py
```
You play against an equilibrium strategy for exactly the rules below. `python src/main.py --bot src/model/ckpts/bot.ckpt` plays the bot of the original report instead, with the rules it was trained for.

## Rules
Both players choose at the same time, every round:

| action | effect |
| --- | --- |
| Charge ("yun") | +1 energy |
| Attack level 1-3 | costs its level in energy |
| Defend level 1-3 | free, stops only an attack of the same level |

- An attack wins unless it is stopped. The higher of two attacks wins, equal attacks cancel.
- You can only defend against a level that your opponent has the energy for.
- At most 4 defences in a row. This is a design choice of this implementation. It is part of the rule (`max_defence`), of the bot's state and of the solver.
- Both players start with 0 energy and can hold at most 8.

All of this lives in one place, `Rule` in [src/model/env.py](./src/model/env.py); the game, the training environment and the solver use the same transition function. A model file stores the rule it was made for.

## Solving, training and evaluating
```
python -m src.model.exact --Smax 8 --Amax 3 --init_energy 0 --max_defence 4 --model_file my_bot.npz
python -m src.model.eval --model_file my_bot.npz --exact --stats
python src/main.py --bot my_bot.npz
python -m pytest tests
```
The first command makes the shipped bot `src/model/ckpts/exact_def4.npz` in about ten seconds. `eval.py --exact` prints the exact exploitability: what a best response wins on average, with a win worth 1, a loss -1 and endless play 0. "Exact" means solved from the full rule table in floating point, not estimated from sampled games. If a policy ends the game too rarely for a reliable result, the solver stops with an error.

| bot | rules | exploitability from the start |
| --- | --- | --- |
| `exact_def4.npz` | above | below 1e-9, also from every other state |
| `bot.ckpt` (original report) | energy at most 5, start at 1, no limit on defences | 0.483 |

`python -m src.model.train` learns a strategy with a state-level double oracle and exact best responses, and stops when the exact exploitability is below 1e-8. `--algo psro` runs the original method and is kept as a historical baseline.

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
- Energy is capped at 8. Before, there was no cap in play, while the bot was trained with a cap of 5.
- A defence against an attack that the opponent cannot afford is no longer offered.
- There are exactly two players, and a bot is made with `Player(name, is_bot=True)`; the name "COM" alone has no effect any more.
- The move of the computer is shown only after you have chosen.

In training and evaluation:
- `train.py` uses the double oracle and energy cap 5, attack level 3 by default (before: PSRO, 2 and 2). The default model file of `train.py` and `eval.py` is `Qh.npz` (before: `Qh.npy`); older files can still be read.
- `eval.py` has no `--Smax` and `--Amax`, because the rule is stored in the model file.
- `YunEnv` stops after 1000 steps by default (before: 20) and no longer ends an episode when a state comes back. `--algo psro` still uses both original settings.
- PSRO no longer trains a last strategy that is never evaluated, and its old metric is now called `pop_regret`.
- An illegal action loses for whichever player makes it; if both act illegally, the round is void. Before, the opponent's illegal actions were not checked, and the agent lost if both were illegal.
- All random numbers come from one seeded generator, so a seed gives other results than in the old code.
